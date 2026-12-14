"""Budgeted Chinese evidence selection with a separate ordering of the returned ten records."""
from collections import Counter
import json,math,re
import moyuan_record_memory as previous
from moyuan_budget_router import retrieve,rerank,BudgetBackend,BudgetFactory
from moyuan_kag_learned import KagLearnedFactory
from moyuan_chinese import chinese
from moyuan_route3 import bucket,search as timeline_search

def head_order(selection,ranking,k=10):
    chosen=set(selection[:k]);front=[i for i in ranking if i in chosen]
    have=set(front);front.extend(i for i in selection[:k] if i not in have)
    return front+selection[k:]

def evidence_order(base,probes,scores,weight,scale):
    if scale=='rank':return rerank(base,probes,scores,weight)
    # Keep information about the size of a neural score gap when adjacent ranks are almost tied.
    logits=[math.log((max(0.,min(1.,p))+1e-6)/(1.-max(0.,min(1.,p))+1e-6)) for p in scores]
    low=min(logits);extent=max(max(logits)-low,1e-6)
    wanted=set(probes);prior=[v for v in base if v in wanted]
    lexical={v:4/(4+j) for j,v in enumerate(prior)}
    ranking=sorted(zip(probes,logits),key=lambda item:-(weight*(item[1]-low)/extent+(1-weight)*lexical.get(item[0],0.)))
    return [v for v,_ in ranking]+[v for v in base if v not in wanted]

def dialogue(raw):
    count=0
    for text in raw:
        speakers={s.casefold() for s,_ in previous.previous.utterances(text)}
        count+=len(speakers-previous.previous.ROLES)>=2
    return count*2>=len(raw)

def source_text(text):
    projected=previous.record_body(text)
    if projected!=text or not text.startswith('{') or '"facts"' not in text[:60]:return projected
    try:obj=json.loads(text)
    except (ValueError,RecursionError):return text
    facts=obj.get('facts') if isinstance(obj,dict) else None
    if not isinstance(facts,list) or len(facts)!=1 or not isinstance(facts[0],dict):return text
    fact=facts[0];body=fact.get('object')
    if fact.get('predicate')=='原话' and fact.get('negated') is False and isinstance(body,str) and dialogue([body]):return body
    return text

def prepare_tokens(model,texts,index=None):
    cache=getattr(index,'_order_token_cache',None)
    if cache is None and index is not None:
        cache={};index._order_token_cache=cache
    if cache is None:
        return model._tokenizer(texts,add_special_tokens=False,padding=False,truncation=False,verbose=False)['input_ids']
    missing=list(dict.fromkeys(v for v in texts if v not in cache))
    if missing:
        ids=model._tokenizer(missing,add_special_tokens=False,padding=False,truncation=False,verbose=False)['input_ids']
        # Bound index-local memory even if a backend renders a distinct view for every question.
        if len(cache)+len(missing)>4096:cache.clear()
        cache.update(zip(missing,ids))
    return [cache[v] for v in texts]

def log_view(text,body_first):
    """Keep subject, content and times while shortening recurrent journal metadata."""
    header,br,rest=text.partition('\n')
    if not br or not previous.ISO.match(text):return text
    rest=re.sub(r'(?m)^([^\n:：]{1,20})[:：]\s*\1在',r'\1：',rest)
    rest=re.sub(r'(\d{4}-\d\d-\d\d) (\d\d:\d\d):00',r'\1 \2',rest)
    rest=rest.replace(header.strip()+' ','当日 ')
    for source,target in (('时间设置了一个主题为',' 日程 '),('的日程，日程的开始时间是','，开始 '),
                          ('，结束时间','，结束 '),('拍摄了一张位于',' 拍照于 '),('地点的照片，照片内容是','，照片内容是'),
                          ('，照片中的文字内容是','，照片文字 '),('，有一条','，'),('，有一通','，通话 ')):
        rest=rest.replace(source,target)
    if body_first:
        match=re.search(r'，(?:照片内容是|内容是)|(?:的短信|的邮件)[:：]',rest)
        if match and rest[match.end():].strip():
            rest=rest[match.end():].strip()+'\n'+rest[:match.start()]
    return header+'\n'+rest

def salient_interior(edges,focus,weights,pairs):
    """Information about the question in a focused passage that is missing from the boundary view."""
    terms=sum(weights.get(t,0.) for t in set(focus)-set(edges))
    new_pairs=(set(zip(focus,focus[1:]))-set(zip(edges,edges[1:])))&pairs
    return terms+1.5*len(new_pairs)

def passages(model,query,raw,policy,index=None):
    import torch
    with model._lock,torch.inference_mode():
        model._load();tok=model._tokenizer
        hdr=tok.encode('<Instruct>: '+model.instruction+'\n<Query>: '+query,add_special_tokens=False,truncation=True,max_length=model.max_length//2)
        head=model._prefix+hdr+tok.encode('\n<Document>: ',add_special_tokens=False)
        maximum=model.max_length-len(head)-len(model._suffix)
        if maximum<1:raise ValueError('query too long')
        mode=policy['mode'];budget=policy['budget']
        views=[log_view(v,mode=='body') for v in raw] if mode in ('fields','body') else raw
        seqs=prepare_tokens(model,views,index)
        sizes=[min(maximum,len(d)) for d in seqs];tail=len(model._suffix);batch=model.batch_size
        def cost(cap):
            lens=[min(n,cap)+tail for n in sizes]
            return len(head)+sum(previous.layout(lens[i:i+batch])[2] for i in range(0,len(lens),batch))
        cap=max(sizes)
        if cost(cap)>budget:
            lo,hi=1,cap
            if cost(lo)>budget:raise ValueError('insufficient budget for this model and query')
            while lo+1<hi:
                mid=(lo+hi)//2
                if cost(mid)<=budget:lo=mid
                else:hi=mid
            cap=lo
        q=tok.encode(query,add_special_tokens=False,truncation=True,max_length=model.max_length//2)
        wanted=set(q);counts=Counter(t for s in seqs for t in wanted.intersection(s))
        weights={t:math.log1p((len(seqs)+1)/(1+counts[t])) for t in wanted}
        pairs=set(zip(q,q[1:]));sep=tok.encode('\n',add_special_tokens=False)
        def clip(d):
            if len(d)<=cap:return d
            if mode in ('ends','adaptive') and cap>=20:
                left=(cap-len(sep))//3;right=cap-len(sep)-left
                edges=d[:left]+sep+d[-right:]
                if mode=='ends':return edges
                focused=previous.previous.fast_focused(d,cap,weights,pairs,sep)
                return focused if salient_interior(edges,focused,weights,pairs)>policy['threshold'] else edges
            return previous.previous.fast_focused(d,cap,weights,pairs,sep)
        pieces=[clip(d) for d in seqs];state=previous.prefix_state(model,head)
        if not previous.shareable(state):
            vals,tr=previous.score_budget(model,query,views,0.,{'easy_tokens':budget-len(head),'hard_tokens':budget-len(head),'width':cap,'minimum':1})
            return vals,{'physical_tokens':len(head)+tr['padded_tokens'],'budget':budget,'width':cap,'shared':False}
        vals,physical,_=previous.run_pack(model,head,pieces,state)
        if physical>budget:raise RuntimeError('measured packed tokens exceed budget')
        return vals,{'physical_tokens':physical,'budget':budget,'width':cap,'shared':True}

def prior_scores(index,text,probes,raw,kind,conf):
    if kind=='roles':
        vals,tr=previous.previous.role_scores(index,text,probes,conf)
        return vals,.65,tr['padded_tokens']
    named=kind=='named'
    views=[previous.previous.attributed(v,text) for v in raw] if named else raw
    cfg={'easy_tokens':2500,'hard_tokens':2880,'width':200,'minimum':44} if named else {'easy_tokens':2112,'hard_tokens':2304,'width':192,'minimum':36}
    vals,tr=previous.score_budget(index.reranker,text,views,conf,cfg)
    return vals,.90 if named else .65,tr['padded_tokens']

def ranked(index,query,scope,policy):
    text,base,probes,conf=retrieve(index,query,scope)
    stored=[index.documents[i]['text'] for i in probes]
    raw=[source_text(t) for t in stored]
    kind=previous.previous.dialogue_kind(raw,text);n=len(probes)
    if kind=='record' and sum(bool(previous.ISO.match(t)) for t in raw)*2>=n:
        views=[p if p!=s else index.rerank_text(i,text) for i,p,s in zip(probes,raw,stored)]
        cfg=policy['records'];scores,tr=passages(index.reranker,text,views,cfg,index)
        candidates=probes[:len(scores)]
        selection=evidence_order(base,candidates,scores,cfg['select'],cfg.get('select_scale','rank'))
        ranking=evidence_order(base,candidates,scores,cfg['order'],cfg['scale'])
        ranked_ids=head_order(selection,ranking)
        return ranked_ids,dict(tr,kind='dated_records',pairs=len(scores),probe_count=n,selected='zh_evidence_order')
    vals,w,cost=prior_scores(index,text,probes,raw,kind,conf)
    selection=rerank(base,probes[:len(vals)],vals,w);pairs=len(vals)
    if kind!='roles' and dialogue(raw):
        cfg=policy['dialogue'];candidates=[i for i in selection[:10] if i in probes]
        # Scope and membership were decided before reading the surrounding conversation.
        projected={i:p for i,p,s in zip(probes,raw,stored) if p!=s}
        views=[projected[i] if i in projected else index.rerank_text(i,text) for i in candidates]
        full,tr=passages(index.reranker,text,views,cfg,index)
        secondary=evidence_order(base,candidates[:len(full)],full,cfg['order'],cfg['scale'])
        a={i:j for j,i in enumerate(secondary)};b={i:j for j,i in enumerate(selection)}
        mix=cfg['context'];ranking=sorted(candidates,key=lambda i:-(mix/(4+a[i])+(1-mix)/(4+b[i])))
        selection=head_order(selection,ranking);pairs+=len(full);cost+=tr['physical_tokens'];kind='dialogue_order'
    return selection,{'kind':kind,'physical_tokens':cost,'pairs':pairs,'probe_count':n,'selected':'zh_evidence_order'}

def search(index,query,*,limit=10,allowed=None,policy):
    if type(limit) is not int or not 1<=limit<=index.candidate_limit:raise ValueError('invalid limit')
    scope=list(range(len(index.documents))) if allowed is None else list(allowed)
    if any(type(i) is not int or not 0<=i<len(index.documents) for i in scope) or len(set(scope))!=len(scope):raise ValueError('invalid scope')
    if not scope or not chinese(query) or bucket(query)=='dated':return timeline_search(index,query,allowed=scope,limit=limit,policy={'plain':'direct','continuity':'direct'})
    ids,index.last_trace=ranked(index,query,scope,policy)
    return [{**index.documents[i],'score':1/(j+1),'source':'evidence-order'} for j,i in enumerate(ids[:limit])]

class OrderBackend(BudgetBackend):
    def search(self,query,*,limit=10):
        if not chinese(query):return super().search(query,limit=limit)
        if self.index is None:
            self.index=self._build();previous.previous.cache_documents(self.index)
        return search(self.index,query,limit=min(limit,self.index.candidate_limit),policy=self.policy)

class OrderFactory(BudgetFactory):
    def _backends(self,documents):
        parent=KagLearnedFactory._backends(self,documents)['hybrid']
        self.last_backend=OrderBackend(parent._build,self.route_policy)
        return {'hybrid':self.last_backend}

def from_config(config,*,memory_profile='general'):
    if memory_profile in ('general','group_chat'):return KagLearnedFactory.from_config(config)
    if memory_profile!='personal_timeline' or not isinstance(config,dict) or not config.get('policy_path'):raise ValueError('personal timeline requires a local expert policy')
    from moyuan_order_policy import POLICY
    fac=OrderFactory.from_config(config)
    if fac.experts is None:raise ValueError('calibrated experts required')
    fac.route_policy=POLICY
    return fac

