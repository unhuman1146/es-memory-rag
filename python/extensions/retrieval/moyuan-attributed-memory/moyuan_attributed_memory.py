"""Chinese personal memory reranking over the same authorized hybrid pool."""
from collections import Counter
import math,re

from moyuan_budget_router import retrieve,rerank,BudgetBackend,BudgetFactory
from moyuan_token_memory import focused,score_budget,blocks
from moyuan_evidence_memory import score_ids,prefix_state,shareable
from moyuan_chinese import chinese
from moyuan_kag_learned import KagLearnedFactory
from moyuan_route3 import bucket,search as timeline_search

TURN=re.compile(r'^([^\s：:]{1,20})[：:]\s*(.*)$')
ROLES={'user','assistant','human','system','用户','助手','助理'}
def utterances(text):
    out=[]
    for line in text.splitlines():
        m=TURN.match(line)
        if m:out.append((m[1],m[2]))
        elif out and line.strip():out[-1]=(out[-1][0],out[-1][1]+'\n'+line)
    return out

def attributed(text,query):
    lines=utterances(text);speakers={s for s,_ in lines if s.casefold() not in ROLES and s in query}
    own=[s+'：'+words for s,words in lines if s in speakers]
    return '\n'.join(own) if own else text

def dialogue_kind(raw,query):
    role_count=named_count=0
    for text in raw:
        names={m[1].casefold() for line in text.splitlines() if (m:=TURN.match(line))}
        if len(names&ROLES)>=2:role_count+=1
        elif len(names)>=2 and any(n in query.casefold() for n in names-ROLES):named_count+=1
    if role_count*2>=len(raw):return 'roles'
    if named_count*2>=len(raw):return 'named'
    return 'record'

def choose_width(sizes,maximum,budget,head,tail,batch_size):
    for width in range(maximum,0,-4):
        lens=[min(s,width)+tail for s in sizes]
        if head+sum(len(b)*max(lens[i] for i in b) for b in blocks(lens,batch_size))<=budget:return width
    return None

def fast_focused(ids,width,weights,pairs,separator):
    """Same windows and earliest-tie rule as focused; vectorize scans on long sessions."""
    import numpy as np
    if len(ids)<384 or len(ids)<=width or width<32:return focused(ids,width,weights,pairs,separator)
    arr=np.asarray(ids,dtype=np.int64);n=len(arr)
    steps=np.zeros((n,2),dtype=np.float64)
    for key,value in weights.items():steps[arr==key,0]=value
    if pairs:
        codes=(arr[:-1]<<32)|arr[1:]
        valid=np.fromiter(((a<<32)|b for a,b in pairs),dtype=np.int64)
        steps[1:,1]=1.5*np.isin(codes,valid)
    # Match the two separate left-to-right additions used by the reference implementation.
    cumulative=np.empty(n+1,dtype=np.float64);cumulative[0]=0
    cumulative[1:]=steps.ravel().cumsum()[1::2]
    def scores(w):return cumulative[w:]-cumulative[:-w]
    first=int(scores(width).argmax());single=ids[first:first+width]
    if n<2*width or cumulative[first+width]==cumulative[first]:return single
    usable=width-len(separator);left=max(12,int(usable*.68));right=usable-left
    a=int(scores(left).argmax());values=scores(right)
    values[max(0,a-right+1):a+left]=-np.inf
    b=int(values.argmax())
    if values[b]<=0:return single
    more=(set(ids[a:a+left])|set(ids[b:b+right]))-set(single)
    if sum(weights.get(k,0.) for k in more)<1.:return single
    x,y=sorted(((a,a+left),(b,b+right)))
    return ids[x[0]:x[1]]+separator+ids[y[0]:y[1]]

def cache_documents(index, byte_limit=32*1024*1024):
    """Only document tokens, owned by this immutable index. Never cache queries or cross-index scores."""
    import numpy as np
    if hasattr(index,'_attributed_token_table'):return
    model=index.reranker
    with model._lock:
        model._load();table={};used=0
        for i,d in enumerate(index.documents):
            text=d['text']
            # Most short personal records are scored in a single native batch and need no second index.
            if not (('assistant：' in text or 'assistant:' in text or '助手：' in text) and len(text)>256):continue
            if used+len(text)*4>byte_limit:continue
            ids=np.asarray(model._tokenizer.encode(text,add_special_tokens=False,verbose=False),dtype=np.int32)
            if used+ids.nbytes<=byte_limit:table[i]=ids;used+=ids.nbytes
        index._attributed_token_table=table

def role_scores(index,query,probes,confidence):
    """Reproduce RC4's frozen zero-share input and forward path, skipping offsets it discards."""
    import torch
    model=index.reranker
    with model._lock,torch.inference_mode():
        model._load();tok=model._tokenizer;cache=getattr(index,'_attributed_token_table',{})
        tokens=[cache[i].tolist() if i in cache else tok.encode(index.documents[i]['text'],add_special_tokens=False,verbose=False) for i in probes]
        hdr=tok.encode(f'<Instruct>: {model.instruction}\n<Query>: {query}',add_special_tokens=False,truncation=True,max_length=model.max_length//2)
        head=model._prefix+hdr+tok.encode('\n<Document>: ',add_special_tokens=False)
        q=tok.encode(query,add_special_tokens=False,truncation=True,max_length=model.max_length//2)
        wanted=set(q);counts=Counter(t for d in tokens for t in wanted.intersection(d))
        weights={t:math.log1p((len(tokens)+1)/(counts[t]+1)) for t in wanted}
        # RC4 counts lines that start with a speaker, and treats two different names as a dialogue.
        from moyuan_evidence_memory import SPEAKER,scored_views
        raw=[index.documents[i]['text'] for i in probes]
        dialog=sum(len({m[1].strip() for m in SPEAKER.finditer(v)})>=2 for v in raw)*2>=len(raw)
        budget=(3472 if dialog else 2480)-(320 if confidence>=.70 else 0)
        state=prefix_state(model,head)
        if not shareable(state):
            return scored_views(model,query,raw,confidence,{'record_tokens':2480,'dialogue_tokens':3472,'max_width':352,'share':0})
        cap=min(352,model.max_length-len(head)-len(model._suffix))
        width=choose_width(list(map(len,tokens)),cap,budget,len(head),len(model._suffix),model.batch_size)
        if width is None or width<28:
            return scored_views(model,query,raw,confidence,{'record_tokens':2480,'dialogue_tokens':3472,'max_width':352,'share':0})
        sep=tok.encode('\n',add_special_tokens=False);pairs=set(zip(q,q[1:]))
        pieces=[fast_focused(d,width,weights,pairs,sep) for d in tokens]
        vals,cost,_=score_ids(model,head,pieces,state)
        assert cost<=budget
        return vals,{'budget':budget,'padded_tokens':cost,'pairs':len(vals),'width':width}

def ranked(index,query,scope,policy):
    text,base,probes,conf=retrieve(index,query,scope)
    raw=[index.documents[i]['text'] for i in probes];kind=dialogue_kind(raw,text);extra={}
    if kind=='roles':
        scores,tr=role_scores(index,text,probes,conf);order=rerank(base,probes[:len(scores)],scores,.65)
    elif kind=='named':
        views=[attributed(v,text) for v in raw]
        scores,tr=score_budget(index.reranker,text,views,conf,{'easy_tokens':2500,'hard_tokens':2880,'width':200,'minimum':44})
        attributed_order=rerank(base,probes[:len(scores)],scores,.90)
        # Multiple high-scoring statements can crowd out equally relevant context near the cutoff.
        crowded=sum(p>=policy['positive'] for p in scores)>=policy['crowded']
        if crowded:
            whole=index.reranker.score(text,[index.rerank_text(i,text) for i in probes])
            original=rerank(base,probes,whole,.85);k=min(10,len(original))
            # Retain the original evidence boundary; use the named speaker's statements to order it.
            pos={v:i for i,v in enumerate(attributed_order)}
            top=sorted(enumerate(original[:k]),key=lambda z:(-(1/(4+z[0])+policy['attribution']/(4+pos[z[1]])),z[0]))
            order=[v for _,v in top]+original[k:]
        else:order=attributed_order
        extra={'whole_record_check':crowded,'saturated':sum(p>=policy['positive'] for p in scores)}
    else:
        config={'easy_tokens':policy['easy'],'hard_tokens':policy['hard'],'width':192,'minimum':36}
        scores,tr=score_budget(index.reranker,text,raw,conf,config)
        order=rerank(base,probes[:len(scores)],scores,policy['weight'])
    return order,{'selected':'zh_attributed','kind':kind,'probe_count':len(probes),'excerpt_pairs':len(scores),'excerpt_tokens':tr['padded_tokens'],**extra}

def search(index,query,*,limit=10,allowed=None,policy):
    if type(limit) is not int or not 1<=limit<=index.candidate_limit:raise ValueError('invalid limit')
    scope=list(range(len(index.documents))) if allowed is None else list(allowed)
    if any(type(i) is not int or not 0<=i<len(index.documents) for i in scope) or len(set(scope))!=len(scope):raise ValueError('invalid scope')
    if not scope or not chinese(query) or bucket(query)=='dated':return timeline_search(index,query,allowed=scope,limit=limit,policy={'plain':'direct','continuity':'direct'})
    order,index.last_trace=ranked(index,query,scope,policy)
    return [{**index.documents[i],'score':1/(j+1),'source':'attributed-memory'} for j,i in enumerate(order[:limit])]

class AttributedBackend(BudgetBackend):
    def search(self,query,*,limit=10):
        if not chinese(query):return super().search(query,limit=limit)
        if self.index is None:
            self.index=self._build();cache_documents(self.index)
        return search(self.index,query,limit=min(limit,self.index.candidate_limit),policy=self.policy)
class AttributedFactory(BudgetFactory):
    def _backends(self,documents):
        parent=KagLearnedFactory._backends(self,documents)['hybrid']
        self.last_backend=AttributedBackend(parent._build,self.route_policy)
        return {'hybrid':self.last_backend}
def from_config(config,*,memory_profile='general'):
    if memory_profile in ('general','group_chat'):return KagLearnedFactory.from_config(config)
    if memory_profile!='personal_timeline' or not isinstance(config,dict) or not config.get('policy_path'):raise ValueError('personal_timeline requires an expert policy')
    from moyuan_attributed_policy import POLICY
    factory=AttributedFactory.from_config(config)
    if factory.experts is None:raise ValueError('calibrated experts required')
    factory.route_policy=dict(POLICY);return factory
