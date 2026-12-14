"""A bounded contextual reread and a second view of evidence near the top-ten boundary."""
import math,re
import moyuan_order_memory as prior
from moyuan_budget_router import retrieve,BudgetBackend,BudgetFactory
from moyuan_kag_learned import KagLearnedFactory
from moyuan_chinese import chinese
from moyuan_route3 import bucket,search as timeline_search

def record_view(t,mode):
    if mode not in ('note','meaning'):return t
    # Keep the note or calendar subject and body next to each other; repeated scheduling fields consume the token limit.
    date,br,body=t.partition('\n')
    if not br or not prior.previous.ISO.match(t):return t
    body=prior.log_view(t,False).partition('\n')[2]
    marker=re.search(r'，(?:照片内容是|内容是)|(?:的短信|的邮件)[:：]',body)
    if marker:
        title=re.split(r'，(?:开始|结束) ',body[:marker.start()],maxsplit=1)[0]
        body=title+'\n'+body[marker.end():]
    if mode=='meaning':
        body=re.sub(r'^(?:[^\s:：]{1,18}[:：]\s*)?(?:当日\s*\d\d:\d\d\s*)?', '',body)
        body=re.sub(r'^(?:记下|写下|创建|记录)了(?:一条|一篇|一个)?(?:标题为)?', '',body)
        return body.strip() or t
    return date+'\n'+body

def select_records(base,ids,values,cfg):
    chosen=prior.evidence_order(base,ids,values,cfg['select'],cfg['selection_scale'])
    ordered=prior.evidence_order(base,ids,values,cfg['order'],cfg['scale'])
    return prior.head_order(chosen,ordered)

def uncertainty(selection,ids,values,confidence):
    probs=dict(zip(ids,values));top=[probs.get(i,0.) for i in selection[:4]]
    if len(top)<2:return 0.
    gap=max(0.,top[0]-max(top[1:]))
    return .65*(1.-gap)+.35*(1.-confidence)

def reread(selection,ids,values,confidence,cfg):
    if len(selection)<2 or uncertainty(selection,ids,values,confidence)<cfg['trigger']:return []
    return [i for i in selection[:cfg['depth']] if i in ids]

def context_order(base,selection,candidates,values,cfg):
    if not values:return selection
    considered=candidates[:len(values)]
    secondary=prior.evidence_order(base,considered,values,cfg['order'],cfg['scale'])
    pos={v:i for i,v in enumerate(secondary)};first={v:i for i,v in enumerate(selection)}
    mix=cfg['context']
    front=sorted(considered,key=lambda v:-(mix/(4+pos[v])+(1-mix)/(4+first[v])))
    pool=set(considered);it=iter(front)
    return [next(it) if v in pool else v for v in selection]

def boundary_docs(selection,probes,cfg):
    return [v for v in selection[cfg['start']:cfg['end']] if v in probes]

def boundary_order(selection,candidates,canonical,cfg):
    if not canonical or len(selection)<=10:return selection
    # Scores refer to the same alternate view for both the incumbent and challenger.
    ranked=sorted(zip(candidates,canonical),key=lambda pair:-pair[1])
    inside=set(selection[:10]);outside=[(v,p) for v,p in ranked if v not in inside]
    incumbents=[(v,p) for v,p in reversed(ranked) if v in inside]
    result=list(selection)
    for (alt,pa),(old,po) in zip(outside[:cfg['swaps']],incumbents):
        if cfg['measure']=='log_odds':
            def odds(p):return math.log((p+1e-8)/(1.-p+1e-8))
            gap=odds(pa)-odds(po)
        else:gap=pa-po
        if pa<cfg['minimum'] or gap<cfg['margin']:break
        a=result.index(old);b=result.index(alt);result[a],result[b]=alt,old
    return result

def ranked(index,query,scope,policy):
    text,base,probes,confidence=retrieve(index,query,scope)
    stored=[index.documents[i]['text'] for i in probes];raw=[prior.source_text(t) for t in stored]
    kind=prior.previous.previous.dialogue_kind(raw,text)
    projected={i:p for i,p,s in zip(probes,raw,stored) if p!=s}
    def views(ids):return [projected[i] if i in projected else index.rerank_text(i,text) for i in ids]
    note=kind=='record' and sum(bool(prior.previous.ISO.match(v)) for v in raw)*2>=len(probes)
    extra=0;triggered=False
    if note:
        cfg=policy['records'];docs=[record_view(t,cfg['view']) for t in views(probes)]
        vals,tr=prior.passages(index.reranker,text,docs,cfg,index)
        order=select_records(base,probes[:len(vals)],vals,cfg)
        pairs=len(vals);cost=tr['physical_tokens'];kind='dated_records'
    else:
        vals,w,cost=prior.prior_scores(index,text,probes,raw,kind,confidence)
        order=prior.rerank(base,probes[:len(vals)],vals,w);pairs=len(vals)
        if kind!='roles' and prior.dialogue(raw):
            cfg=policy['dialogue'];selected=reread(order,probes,vals,confidence,cfg)
            if selected:
                arr,tr=prior.passages(index.reranker,text,views(selected),cfg,index)
                order=context_order(base,order,selected,arr,cfg)
                cost+=tr['physical_tokens'];extra=len(arr);pairs+=extra;triggered=True
            kind='dialogue_order'
        elif kind=='roles':
            cfg=policy['roles'];selected=boundary_docs(order,probes,cfg)
            if len(order)>10 and selected and confidence<=cfg['max_conf']:
                # Use the native canonical view, bounded to the selected part of the pool.
                scores=index.reranker.score(text,views(selected));order=boundary_order(order,selected,scores,cfg)
                extra=len(scores);pairs+=extra;triggered=True
    return order,{'kind':kind,'main_tokens':cost,'pairs':pairs,'extra_pairs':extra,'reread':triggered,'probe_count':len(probes),'selected':'zh_conditional'}

def search(index,query,*,limit=10,allowed=None,policy):
    if type(limit) is not int or not 1<=limit<=index.candidate_limit:raise ValueError('invalid limit')
    scope=list(range(len(index.documents))) if allowed is None else list(allowed)
    if any(type(i) is not int or not 0<=i<len(index.documents) for i in scope) or len(set(scope))!=len(scope):raise ValueError('invalid scope')
    if not scope or not chinese(query) or bucket(query)=='dated':return timeline_search(index,query,allowed=scope,limit=limit,policy={'plain':'direct','continuity':'direct'})
    ids,index.last_trace=ranked(index,query,scope,policy)
    return [{**index.documents[i],'score':1/(p+1),'source':'conditional-memory'} for p,i in enumerate(ids[:limit])]

class ConditionalBackend(BudgetBackend):
    def search(self,query,*,limit=10):
        if not chinese(query):return super().search(query,limit=limit)
        if self.index is None:
            self.index=self._build();prior.previous.previous.cache_documents(self.index)
        return search(self.index,query,limit=min(limit,self.index.candidate_limit),policy=self.policy)

class ConditionalFactory(BudgetFactory):
    def _backends(self,documents):
        base=KagLearnedFactory._backends(self,documents)['hybrid']
        self.last_backend=ConditionalBackend(base._build,self.route_policy);return {'hybrid':self.last_backend}

def from_config(config,*,memory_profile='general'):
    if memory_profile in ('general','group_chat'):return KagLearnedFactory.from_config(config)
    if memory_profile!='personal_timeline' or not isinstance(config,dict) or not config.get('policy_path'):raise ValueError('personal timeline requires a local expert policy')
    from moyuan_conditional_policy import POLICY
    fac=ConditionalFactory.from_config(config)
    if fac.experts is None:raise ValueError('calibrated experts required')
    fac.route_policy=POLICY;return fac

