"""Token-budgeted reranking for dated personal records in the authorized RC5 retrieval pool."""
from collections import Counter
from copy import copy
import json,math,re
import numpy as np
import moyuan_attributed_memory as previous
from moyuan_budget_router import retrieve,rerank,BudgetBackend,BudgetFactory
from moyuan_chinese import chinese
from moyuan_route3 import bucket,search as timeline_search
from moyuan_kag_learned import KagLearnedFactory
from moyuan_evidence_memory import prefix_state,shareable
from moyuan_token_memory import score_budget
ISO=re.compile(r'^\d{4}-\d\d-\d\d\s*\n')
STAMP=r'(\d{4}-\d\d-\d\d) (\d\d:\d\d)(?::00)?'
def record_body(text):
    """The 2.4.7 service may store a source-linked verbatim entry in a JSON fact envelope."""
    if not text.startswith('{') or '"facts"' not in text[:60]:return text
    try:data=json.loads(text)
    except (ValueError,RecursionError):return text
    facts=data.get('facts') if isinstance(data,dict) else None
    if not isinstance(facts,list) or len(facts)!=1 or not isinstance(facts[0],dict):return text
    fact=facts[0];body=fact.get('object')
    if fact.get('predicate')=='原话' and fact.get('negated') is False and isinstance(body,str) and ISO.match(body):return body
    return text
def compact(text):
    """Normalize recurrent log wording while retaining names, times, amounts and free text."""
    text=re.sub(r'(?m)^([^\n：:]{1,20})[:：] *\1在',r'\1 ',text)
    text=re.sub(STAMP,r'\1 \2',text)
    for before,after in (('时间设置了一个主题为',' 日程：'),('的日程，日程的开始时间是','；开始 '),('，结束时间','；结束'),
                         ('拍摄了一张位于',' 拍照地点：'),('的照片，照片内容是','；照片：'),('，照片中的文字内容是','；文字：'),
                         ('，内容是','；内容：'),('，有一条',' ')):
        text=text.replace(before,after)
    return text

def content_view(text,query):
    """Put self-reports and record contents before repetitive logging metadata."""
    lines=text.splitlines()
    if not lines:return text
    messages=previous.utterances('\n'.join(lines[1:]))
    replies=[(s,t) for s,t in messages if s.casefold().endswith(('assistant','助手','助理'))]
    own=[(s,t) for s,t in messages if not s.casefold().endswith(('assistant','助手','助理'))]
    if own and replies:
        first,second=(replies,own) if re.search(r'你.{0,4}(建议|推荐|回复)|给我的(建议|方案)',query) else (own,replies)
        primary='\n'.join(s+'：'+t for s,t in first)
        # Include context from the other role without allowing long replies to dominate the view.
        context='\n'.join(s+'：'+t for s,t in second)
        return lines[0]+'\n'+primary+'\n'+context[:max(48,len(primary)//2)]
    view=compact(text)
    date,sep,body=view.partition('\n')
    split=re.search(r'；(内容|照片)：[：:]?',body)
    if not sep or not split:return view
    return date+'\n'+body[split.end():]+'\n'+body[:split.start()]

def layout(lengths):
    """Best-fit decreasing into a small rectangular batch; each document retains its own causal segment."""
    largest=max(lengths);order=sorted(range(len(lengths)),key=lambda i:(-lengths[i],i))
    best=None
    for cap in dict.fromkeys((largest,(largest*5+3)//4,(largest*3+1)//2)):
        groups=[];used=[]
        for i in order:
            room=[j for j,s in enumerate(used) if s+lengths[i]<=cap]
            if room:
                k=max(room,key=used.__getitem__);used[k]+=lengths[i];groups[k].append(i)
            else:groups.append([i]);used.append(lengths[i])
        width=max(used);cost=len(groups)*width;key=(cost*(1+width/6000),width)
        if best is None or key<best[0]:best=(key,groups,width,cost)
    return best[1:]

def run_pack(model,head,passages,state=None):
    import torch
    suffix=model._suffix;seqs=[p+suffix for p in passages];lengths=list(map(len,seqs))
    state=prefix_state(model,head) if state is None else state
    physical=len(head)
    if not shareable(state):
        raise ValueError('packed attention requires a shareable Qwen prefix')
    scores=[0.]*len(seqs)
    for start in range(0,len(seqs),model.batch_size):
        lens=lengths[start:start+model.batch_size];groups,width,cost=layout(lens);n=len(groups);h=len(head)
        ids=np.full((n,width),model._tokenizer.pad_token_id,dtype=np.int64);pos=np.full((n,width),h,dtype=np.int64)
        mask=np.zeros((n,1,width,h+width),dtype=np.bool_);mask[:,:,:,:h]=True
        by=[];last=[];indices=[]
        for lane,group in enumerate(groups):
            off=0
            for j in group:
                stop=off+lens[j];ids[lane,off:stop]=seqs[start+j];pos[lane,off:stop]=np.arange(h,h+lens[j])
                mask[lane,0,off:stop,h+off:h+stop]=np.tri(lens[j],dtype=np.bool_)
                by.append(lane);last.append(stop-1);indices.append(start+j);off=stop
        cache=copy(state);cache.layers=[]
        for layer in state.layers:
            local=copy(layer);local.keys=layer.keys.expand(n,-1,-1,-1);local.values=layer.values.expand(n,-1,-1,-1);cache.layers.append(local)
        def tensor(a):return torch.as_tensor(a,device=model.device)
        hidden=model._model.model(input_ids=tensor(ids),position_ids=tensor(pos),attention_mask={'full_attention':tensor(mask)},
                         past_key_values=cache,use_cache=True).last_hidden_state
        final=hidden[tensor(by),tensor(last)];weights=model._model.lm_head.weight[[model._no,model._yes]]
        prob=torch.nn.functional.linear(final,weights).float().softmax(-1)[:,1].tolist()
        for i,s in zip(indices,prob):scores[i]=s
        physical+=cost
    model.pairs_scored+=len(scores)
    return scores,physical,True

def record_scores(model,query,texts,policy):
    import torch
    with model._lock,torch.inference_mode():
        model._load();tok=model._tokenizer
        hdr=tok.encode(f'<Instruct>: {model.instruction}\n<Query>: {query}',add_special_tokens=False,truncation=True,max_length=model.max_length//2)
        head=model._prefix+hdr+tok.encode('\n<Document>: ',add_special_tokens=False)
        max_doc=model.max_length-len(head)-len(model._suffix)
        if max_doc<1:raise ValueError('query leaves no document capacity')
        if policy.get('content_first'):
            views=[content_view(t,query) for t in texts]
        elif policy.get('speaker_first'):
            views=[content_view(t,query) if re.search(r'(?im)^[^\n：:]{0,20}(?:assistant|助手|助理)[：:]',t)
                   else (compact(t) if policy['compact'] else t) for t in texts]
        else:
            views=[compact(t) for t in texts] if policy['compact'] else texts
        state=prefix_state(model,head)
        if not shareable(state):
            remaining=policy['budget']-len(head)
            cfg={'easy_tokens':remaining,'hard_tokens':remaining,'width':max_doc,'minimum':36}
            vals,tr=score_budget(model,query,views,0.,cfg)
            return vals,{'budget':policy['budget'],'physical_tokens':len(head)+tr['padded_tokens'],'shared':False,
                         'width':tr['width'],'pairs':len(vals),'excerpted':tr['excerpted'],'source_tokens':tr['source_tokens'],'view_tokens':tr['passage_tokens']}
        seqs=tok(views,add_special_tokens=False,padding=False,truncation=False,verbose=False)['input_ids']
        sizes=[min(max_doc,len(s)) for s in seqs];tail=len(model._suffix);budget=policy['budget']
        def cost(cap):
            lens=[min(s,cap)+tail for s in sizes]
            return len(head)+sum(layout(lens[k:k+model.batch_size])[2] for k in range(0,len(lens),model.batch_size))
        cap=max(sizes,default=0)
        if cost(cap)>budget:
            choices=range(max(1,cap-4),0,-4)
            cap=next((width for width in choices if cost(width)<=budget),1)
            if cost(cap)>budget:raise ValueError('record budget cannot fit one token per candidate')
        q=tok.encode(query,add_special_tokens=False,truncation=True,max_length=model.max_length//2);wanted=set(q)
        counter=Counter(t for d in seqs for t in wanted.intersection(d));w={t:math.log1p((len(seqs)+1)/(counter[t]+1)) for t in wanted}
        sep=tok.encode('\n',add_special_tokens=False);pairs=set(zip(q,q[1:]))
        pieces=[d[:max_doc] if cap>=max_doc or len(d)<=cap else previous.fast_focused(d,cap,w,pairs,sep) for d in seqs]
        scores,physical,shared=run_pack(model,head,pieces,state)
        if shared and physical>budget:raise RuntimeError('packed token budget exceeded')
        if not all(math.isfinite(s) and 0<=s<=1 for s in scores):raise RuntimeError('invalid reranker score')
        return scores,{'budget':budget,'physical_tokens':physical,'shared':shared,'width':cap,'pairs':len(scores),
                      'excerpted':sum(len(piece)<len(d) for piece,d in zip(pieces,seqs)),'source_tokens':sum(map(len,seqs)),'view_tokens':sum(map(len,pieces))}

def ranked(index,query,scope,policy):
    text,base,probes,confidence=retrieve(index,query,scope)
    source=[index.documents[i]['text'] for i in probes]
    raw=[record_body(t) for t in source];kind=previous.dialogue_kind(raw,text)
    if kind=='record' and sum(bool(ISO.match(t)) for t in raw)*2>=len(raw):
        views=[projected if projected!=stored else index.rerank_text(i,text) for i,projected,stored in zip(probes,raw,source)]
        values,trace=record_scores(index.reranker,text,views,policy)
        order=rerank(base,probes[:len(values)],values,policy['weight'])
        return order,dict(trace,route='expert-cascade',selected='zh_record_recall',kind='dated_records',probe_count=len(probes),reranker_pairs=len(values))
    # These are the shipped RC5 paths, including its single-pass named-speaker choice.
    if kind=='roles':
        values,tr=previous.role_scores(index,text,probes,confidence);weight=.65
    else:
        views=[previous.attributed(t,text) for t in raw] if kind=='named' else raw
        cfg={'easy_tokens':2500,'hard_tokens':2880,'width':200,'minimum':44} if kind=='named' else {'easy_tokens':2112,'hard_tokens':2304,'width':192,'minimum':36}
        values,tr=score_budget(index.reranker,text,views,confidence,cfg);weight=.90 if kind=='named' else .65
    order=rerank(base,probes[:len(values)],values,weight)
    return order,{'route':'expert-cascade','selected':'zh_record_recall','kind':kind,'probe_count':len(probes),'reranker_pairs':len(values),'pairs':len(values),'physical_tokens':tr['padded_tokens']}

def search(index,query,*,limit=10,allowed=None,policy):
    if type(limit) is not int or not 1<=limit<=index.candidate_limit:raise ValueError('invalid limit')
    scope=list(range(len(index.documents))) if allowed is None else list(allowed)
    if any(type(i) is not int or not 0<=i<len(index.documents) for i in scope) or len(set(scope))!=len(scope):raise ValueError('invalid scope')
    if not scope or not chinese(query) or bucket(query)=='dated':return timeline_search(index,query,allowed=scope,limit=limit,policy={'plain':'direct','continuity':'direct'})
    order,index.last_trace=ranked(index,query,scope,policy)
    return [{**index.documents[i],'score':1/(p+1),'source':'record-memory'} for p,i in enumerate(order[:limit])]
class RecordBackend(BudgetBackend):
    def search(self,query,*,limit=10):
        if not chinese(query):return super().search(query,limit=limit)
        if self.index is None:
            self.index=self._build();previous.cache_documents(self.index)
        return search(self.index,query,limit=min(limit,self.index.candidate_limit),policy=self.policy)
class RecordFactory(BudgetFactory):
    def _backends(self,documents):
        parent=KagLearnedFactory._backends(self,documents)['hybrid']
        self.last_backend=RecordBackend(parent._build,self.route_policy);return {'hybrid':self.last_backend}
def from_config(config,*,memory_profile='general'):
    if memory_profile in ('general','group_chat'):return KagLearnedFactory.from_config(config)
    if memory_profile!='personal_timeline' or not isinstance(config,dict) or not config.get('policy_path'):raise ValueError('personal timeline requires an expert policy')
    from moyuan_record_policy import POLICY
    factory=RecordFactory.from_config(config)
    if factory.experts is None:raise ValueError('calibrated experts required')
    factory.route_policy=dict(POLICY);return factory
