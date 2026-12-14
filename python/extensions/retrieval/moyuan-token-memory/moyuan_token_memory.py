"""Chinese personal-memory reranking under an actual padded-token budget."""
from collections import Counter
import math

from moyuan_budget_router import BudgetBackend, BudgetFactory, retrieve, rerank
from moyuan_chinese import chinese
from moyuan_kag_learned import KagLearnedFactory
from moyuan_route3 import bucket, search as timeline_search

def blocks(lengths, batch_size):
    """Stable length buckets; a second forward pass is worthwhile only for a large padding saving."""
    ordered=sorted(range(len(lengths)),key=lambda i:(lengths[i],i))
    batches=[]
    for start in range(0,len(ordered),batch_size):
        group=ordered[start:start+batch_size]
        if len(group)>=8:
            half=len(group)//2
            saved=half*(lengths[group[-1]]-lengths[group[half-1]])
            if saved > .28*len(group)*lengths[group[-1]]:
                batches.extend((group[:half],group[half:]))
                continue
        batches.append(group)
    return batches

def allocate(sizes, overhead, model_limit, batch_size, policy, confidence):
    total=policy['easy_tokens'] if confidence>=.70 else policy['hard_tokens']
    if total<overhead+1 or overhead>=model_limit:raise ValueError('prompt exceeds token budget')
    width=min(policy['width'],model_limit-overhead)
    def cost(n,cap):
        lengths=[overhead+min(cap,s) for s in sizes[:n]]
        return sum(len(g)*max(lengths[i] for i in g) for g in blocks(lengths,batch_size))
    floor=min(width,policy['minimum'])
    n=len(sizes)
    while n>1 and cost(n,floor)>total:n-=1
    # Bucket splitting can make padding cost discontinuous. Search descending rather than assume monotonicity.
    for cap in range(width,0,-4):
        if cost(n,cap)<=total:return n,cap,total
    if cost(n,1)<=total:return n,1,total
    raise ValueError('insufficient token budget')

def focused(ids, width, weights, pairs, separator):
    if len(ids)<=width:return ids
    if width<8:return ids[:width]
    # Accumulate token and consecutive-token matches once across the entire record.
    prefix=[0.];previous=None
    for token in ids:
        prefix.append(prefix[-1]+weights.get(token,0.)+(1.5 if (previous,token) in pairs else 0.))
        previous=token
    def best(span, excluded=None):
        starts=range(len(ids)-span+1)
        return max((i for i in starts if excluded is None or i+span<=excluded[0] or i>=excluded[1]),
                   key=lambda i:(prefix[i+span]-prefix[i],-i),default=None)
    first=best(width)
    if width<32 or len(ids)<2*width or prefix[first+width]==prefix[first]:
        return ids[first:first+width]
    # Keep two passages when they recover distinct question tokens in a distant part of the record.
    usable=width-len(separator)
    left=max(12,int(usable*.68));right=usable-left
    a=best(left);b=best(right,(a,a+left))
    if b is not None:
        one=set(ids[first:first+width]);extra=(set(ids[a:a+left])|set(ids[b:b+right]))-one
        if sum(weights.get(k,0.) for k in extra)>=1.0 and prefix[b+right]>prefix[b]:
            spans=sorted([(a,a+left),(b,b+right)])
            return ids[spans[0][0]:spans[0][1]]+separator+ids[spans[1][0]:spans[1][1]]
    return ids[first:first+width]

def score_budget(model,query,texts,confidence,policy):
    """Pack exact Qwen chat-template ids; return the original yes/no probabilities in pool order."""
    import torch
    if not texts:return [],{}
    with model._lock:
        model._load()
        tok=model._tokenizer
        header=tok.encode(f'<Instruct>: {model.instruction}\n<Query>: {query}',add_special_tokens=False,
                          truncation=True,max_length=model.max_length//2)
        head=model._prefix+header+tok.encode('\n<Document>: ',add_special_tokens=False)
        tail=model._suffix
        tokens=tok(texts,add_special_tokens=False,padding=False,truncation=False,verbose=False)['input_ids']
        n,width,total=allocate([len(t) for t in tokens],len(head)+len(tail),model.max_length,model.batch_size,policy,confidence)
        question=tok.encode(query,add_special_tokens=False,truncation=True,max_length=model.max_length//2)
        wanted=set(question);counts=Counter(t for doc in tokens for t in wanted.intersection(doc))
        weights={t:math.log1p((len(tokens)+1)/(1+counts[t])) for t in wanted}
        pairs=set(zip(question,question[1:]));separator=tok.encode('\n',add_special_tokens=False)
        passages=[focused(ids,width,weights,pairs,separator) for ids in tokens[:n]]
        seq=[head+piece+tail for piece in passages];lengths=[len(s) for s in seq]
        batches=blocks(lengths,model.batch_size);padded=sum(len(b)*max(lengths[i] for i in b) for b in batches)
        if padded>total or max(lengths)>model.max_length:raise RuntimeError('token accounting error')
        scores=[0.]*n
        with torch.inference_mode():
            for batch in batches:
                inputs=tok.pad({'input_ids':[seq[i] for i in batch]},padding=True,return_tensors='pt').to(model.device)
                logits=model._model(**inputs,logits_to_keep=1,use_cache=False).logits[:,-1,:]
                prob=torch.softmax(logits[:,[model._no,model._yes]].float(),dim=-1)[:,1].cpu().tolist()
                for i,value in zip(batch,prob):scores[i]=value
                model.pairs_scored+=len(batch)
        trace={'budget':total,'padded_tokens':padded,'real_tokens':sum(lengths),'source_tokens':sum(map(len,tokens[:n])),
               'passage_tokens':sum(map(len,passages)),'excerpted':sum(len(s)<len(doc) for s,doc in zip(passages,tokens)),
               'pairs':n,'batches':len(batches),'width':width}
        return scores,trace

def search(index,query,*,limit=10,allowed=None,policy):
    if type(limit) is not int or not 1<=limit<=index.candidate_limit:raise ValueError('invalid limit')
    current=list(range(len(index.documents))) if allowed is None else list(allowed)
    if any(type(i) is not int or not 0<=i<len(index.documents) for i in current) or len(set(current))!=len(current):
        raise ValueError('invalid scope')
    if not current or not chinese(query) or bucket(query)=='dated':
        return timeline_search(index,query,limit=limit,allowed=current,policy={'plain':'direct','continuity':'direct'})
    text,base,probes,confidence=retrieve(index,query,current)
    scores,trace=score_budget(index.reranker,text,[index.documents[i]['text'] for i in probes],confidence,policy)
    ordered=rerank(base,probes[:len(scores)],scores,policy['weight'])
    index.last_trace={**trace,'route':'expert-cascade','selected':'zh_token_budget','reranker_pairs':len(scores)}
    return [{**index.documents[i],'source':'chinese-token-memory','score':1/(p+1)} for p,i in enumerate(ordered[:limit])]

class TokenBackend(BudgetBackend):
    def search(self,query,*,limit=10):
        if not chinese(query):return super().search(query,limit=limit)
        if self.index is None:self.index=self._build()
        return search(self.index,query,limit=min(limit,self.index.candidate_limit),policy=self.policy)

class TokenFactory(BudgetFactory):
    def _backends(self,documents):
        parent=KagLearnedFactory._backends(self,documents)['hybrid']
        self.last_backend=TokenBackend(parent._build,self.route_policy)
        return {'hybrid':self.last_backend}

def from_config(config,*,memory_profile='general'):
    if memory_profile in ('general','group_chat'):return KagLearnedFactory.from_config(config)
    if memory_profile!='personal_timeline':raise ValueError('unknown memory profile')
    if not isinstance(config,dict) or not config.get('policy_path'):raise ValueError('personal_timeline requires the 2.4.x expert policy_path')
    from moyuan_token_policy import POLICY
    factory=TokenFactory.from_config(config)
    if factory.experts is None:raise ValueError('calibrated experts required')
    factory.route_policy=dict(POLICY)
    return factory
