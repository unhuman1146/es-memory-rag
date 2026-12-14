"""Chinese personal-memory routing, trained selection is provided by the caller."""
import math
import re

from moyuan.learned_memory import _BoundBackend
from moyuan.learned_retrieval import rank, rrf, tokenize
from moyuan_chinese import chinese, ChineseMemoryFactory, query_parts, EVENT_DATE
from moyuan_kag_learned import KagLearnedFactory

CUES=re.compile(r'为什么|原因|后来|最后|当时|之前|改成|改为|决定|变更|取消|仍然|上次|答复|回复|最初|现在|目前|最新|原来|怎样|怎么')
OPTIONS=('direct','expert','neural8','neural16','context8','context16')
def bucket(query):
    _,dates,clauses=query_parts(query)
    if dates or len(clauses)>1:return 'dated'
    return 'continuity' if CUES.search(query) else 'plain'

def lexical_scores(index,text,allowed):
    import numpy as np
    model=index.bm25
    mask=np.zeros(model.n,dtype=bool);mask[allowed]=True
    out=np.zeros(model.n,dtype=np.float32)
    if not allowed:return out
    avg=max(float(model.lengths[mask].mean()),1)
    cache=index.__dict__.setdefault('_route3_postings',{})
    for token in set(tokenize(text)):
        postings=model.postings.get(token)
        if not postings:continue
        if token not in cache:
            values=np.asarray(postings,dtype=np.int32);cache[token]=(values[:,0],values[:,1].astype(np.float32))
        ix,tf=cache[token];ok=mask[ix];ix=ix[ok];tf=tf[ok]
        if not len(ix):continue
        idf=math.log(1+(len(allowed)-len(ix)+.5)/(len(ix)+.5))
        out[ix]+=idf*tf*(model.k1+1)/(tf+model.k1*(1-model.b+model.b*model.lengths[ix]/avg))
    return out

def date_matches(index,allowed,targets):
    if not targets:return set()
    by_key,seen=index.__dict__.setdefault('_route3_dates',({},set()))
    permitted=set(allowed)
    for i in permitted-seen:
        for ys,ms,ds in EVENT_DATE.findall(index.documents[i]['text'][:220]):
            y,m,d=int(ys),int(ms),int(ds)
            for key in ((y,m,d),(None,m,d),(y,m,None),(None,m,None)):
                by_key.setdefault(key,set()).add(i)
        seen.add(i)
    hits=set()
    for key in targets:hits.update(by_key.get(key,()))
    return permitted&hits

def pool(index,text,v,allowed,targets):
    dense=rank(index.vectors@v,allowed)
    lex=lexical_scores(index,text,allowed);words=[i for i in rank(lex,allowed) if lex[i]>0]
    base=rrf([dense[:256],words[:256]],weights=[.62,.38],k=14)
    match=date_matches(index,allowed,targets)
    if match:
        local=rrf([[i for i in dense if i in match][:96],[i for i in words if i in match][:96]],weights=[.6,.4],k=10)
        w=.70 if all(t[2] is not None for t in targets) else .44
        base=rrf([base[:192],local],weights=[1-w,w],k=7)
    return base

def adjacent(index,i,j,allowed):
    if j not in allowed:return False
    a,b=index.documents[i],index.documents[j]
    ma,mb=a.get('metadata',{}),b.get('metadata',{})
    if ma.get('owner')!=mb.get('owner'):return False
    if ma.get('session') is not None:return ma['session']==mb.get('session') and ma.get('thread')==mb.get('thread')
    day=a['text'][:10]
    return bool(re.fullmatch(r'\d{4}-\d\d-\d\d',day)) and day==b['text'][:10]

def search(index,query,*,allowed=None,limit=10,policy=None,forced=None):
    if type(limit) is not int or not 1<=limit<=index.candidate_limit:raise ValueError('invalid limit')
    current=list(range(len(index.documents))) if allowed is None else list(allowed)
    if any(type(i) is not int or not 0<=i<len(index.documents) for i in current):raise ValueError('invalid scope')
    if not current:
        index.last_trace={'route':'expert-cascade','selected':'empty','reranker_pairs':0};return []
    if not chinese(query):return index.search(query,allowed=current,limit=limit)
    text,dates,clauses=query_parts(query);kind=bucket(query)
    route='direct' if kind=='dated' else (forced or policy[kind])
    if route not in OPTIONS:raise ValueError('unknown Chinese route')
    if route in ('expert','neural8','neural16'):
        return index.search(query,allowed=current,limit=limit,route={'expert':None,'neural8':'probe8','neural16':'probe16'}[route])
    parts=clauses if len(clauses)>1 else [text]
    vectors=index.embedding.encode_queries(parts)
    pools=[pool(index,p,v,current,query_parts(p)[1] if len(parts)>1 else dates) for p,v in zip(parts,vectors)]
    used=0
    if len(pools)>1:
        ordered=list(dict.fromkeys(i for col in zip(*(p[:limit] for p in pools)) for i in col))
    else:
        ordered=pools[0]
        if route.startswith('context') and ordered:
            n=int(route.removeprefix('context'));permitted=set(current)
            related=list(dict.fromkeys(j for i in ordered[:6] for j in (i-1,i+1) if adjacent(index,i,j,permitted)))
            shortlist=list(dict.fromkeys(ordered[:max(1,n*3//4)]+related+ordered))[:n]
            passages=[]
            for i in shortlist:
                body=index.rerank_text(i,text)
                ctx=[index.documents[j]['text'][:100] for j in (i-1,i+1) if adjacent(index,i,j,permitted)]
                passages.append(body+('\n相邻记录，仅供理解：'+'；'.join(ctx) if ctx else ''))
            probs=index.reranker.score(text,passages)
            if len(probs)!=len(shortlist) or any(not math.isfinite(p) or not 0<=p<=1 for p in probs):raise ValueError('invalid neural score')
            neural=[i for _,i in sorted(zip(probs,shortlist),key=lambda x:(-x[0],x[1]))]
            ordered=rrf([neural,ordered[:max(limit,50)]],weights=[.78,.22],k=5);used=len(shortlist)
    index.last_trace={'route':'expert-cascade','selected':'zh3_'+route,'reranker_pairs':used}
    return [{**index.documents[i],'score':1/(j+1),'source':'chinese-memory-router'} for j,i in enumerate(ordered[:limit])]

class RoutedBackend(_BoundBackend):
    def __init__(self,build,policy):
        super().__init__(build);self.policy=dict(policy)
    def search(self,query,*,limit=10):
        if not chinese(query):return super().search(query,limit=limit)
        if self.index is None:self.index=self._build()
        return search(self.index,query,limit=min(limit,self.index.candidate_limit),policy=self.policy)

class ProfileFactory(ChineseMemoryFactory):
    def _backends(self,documents):
        parent=KagLearnedFactory._backends(self,documents)['hybrid']
        if self.experts is None:raise ValueError('frozen expert policy required')
        self.last_backend=RoutedBackend(parent._build,self.route_policy)
        return {'hybrid':self.last_backend}

def from_config(config,*,memory_profile='general'):
    if memory_profile in ('general','group_chat'):
        return KagLearnedFactory.from_config(config)
    if memory_profile!='personal_timeline':raise ValueError('unknown memory profile')
    from moyuan_route3_policy import ROUTES
    factory=ProfileFactory.from_config(config);factory.route_policy=ROUTES.copy()
    return factory

