"""Scoped personal-memory reranking with query-local prefix reuse and dialogue coverage."""
from collections import Counter
from copy import copy
import math
import re

from moyuan_budget_router import BudgetBackend, BudgetFactory, retrieve, rerank
from moyuan_token_memory import focused, blocks
from moyuan_chinese import chinese
from moyuan_kag_learned import KagLearnedFactory
from moyuan_route3 import bucket,search as timeline_search

SPEAKER=re.compile(r'(?m)^([^\n：:]{1,24})[：:]')
class Mark(int):
    def __new__(cls,token,position):
        v=int.__new__(cls,token);v.position=position;return v

def context_view(tokens,width,weights,bigrams,separator,offsets,lines,share):
    if len(tokens)<=width or not share or len(lines)<2:
        return focused(tokens,width,weights,bigrams,separator)
    # Keep the strongest focused view. Use the remaining slots to show other speakers' turns.
    marked=[Mark(t,i) for i,t in enumerate(tokens)]
    keep={v.position for v in focused(marked,max(8,int(width*(1-share))),weights,bigrams,separator) if isinstance(v,Mark)}
    # Split on source utterance boundaries, using the original tokenizer's character offsets.
    import bisect
    starts=[a for a,b in offsets]
    boundaries=sorted({0,*(bisect.bisect_left(starts,n) for n in lines),len(tokens)})
    gaps=[(a,b) for a,b in zip(boundaries,boundaries[1:]) if b>a and sum(i in keep for i in range(a,b))<(b-a)*.55]
    if not gaps:return focused(tokens,width,weights,bigrams,separator)
    gaps.sort(key=lambda ab:(-sum(weights.get(t,0.) for t in set(tokens[ab[0]:ab[1]])),ab[0]))
    remaining=width-len(keep)
    for at,(a,b) in enumerate(gaps):
        allowance=min(b-a,max(1,remaining//(len(gaps)-at)))
        view=focused(marked[a:b],allowance,weights,bigrams,separator)
        chosen={v.position for v in view if isinstance(v,Mark)}-keep
        keep.update(chosen);remaining-=len(chosen)
    # Fill any spare capacity by extending context adjacent to selected words.
    while len(keep)<width:
        before=len(keep)
        for i in sorted(keep):
            for j in (i-1,i+1):
                if len(keep)<width and 0<=j<len(tokens):keep.add(j)
        if len(keep)==before:break
    return [tokens[i] for i in sorted(keep)]

def prepare(model,query,texts):
    tok=model._tokenizer
    header=tok.encode(f'<Instruct>: {model.instruction}\n<Query>: {query}',add_special_tokens=False,truncation=True,max_length=model.max_length//2)
    head=model._prefix+header+tok.encode('\n<Document>: ',add_special_tokens=False)
    enc=tok(texts,add_special_tokens=False,truncation=False,return_offsets_mapping=True,verbose=False)
    q=tok.encode(query,add_special_tokens=False,truncation=True,max_length=model.max_length//2)
    wanted=set(q);tokens=enc['input_ids'];counts=Counter(i for row in tokens for i in wanted.intersection(row))
    weights={i:math.log1p((len(tokens)+1)/(counts[i]+1)) for i in wanted}
    starts=[];dialogues=[]
    for text in texts:
        turns=list(SPEAKER.finditer(text));multi=len({m[1].strip() for m in turns})>=2
        starts.append([m.start() for m in turns] if multi else []);dialogues.append(multi)
    return head,tokens,enc['offset_mapping'],starts,sum(dialogues)*2>=len(texts),weights,set(zip(q,q[1:]))

def prefix_state(model,head):
    import torch
    return model._model.model(input_ids=torch.tensor([head],device=model.device),use_cache=True).past_key_values

def shareable(ref):
    return hasattr(ref,'layers') and all(type(layer).__name__=='DynamicLayer' for layer in ref.layers)

def score_ids(model,head,passages,ref=None):
    """A prefix is computed once per call, never shared between users or requests."""
    import torch
    core=model._model
    lengths=[len(p)+len(model._suffix) for p in passages]
    order=blocks(lengths,model.batch_size);scores=[0.]*len(passages)
    ref=prefix_state(model,head) if ref is None else ref
    compatible=shareable(ref)
    token_cost=len(head)
    if not compatible:
        # Generic Transformers cache implementations can still score the same selected evidence exactly.
        for b in order:
            seq=[head+passages[i]+model._suffix for i in b]
            inp=model._tokenizer.pad({'input_ids':seq},padding=True,return_tensors='pt').to(model.device)
            logits=core(**inp,logits_to_keep=1,use_cache=False).logits[:,-1,:]
            vals=logits[:,[model._no,model._yes]].float().softmax(-1)[:,1].cpu().tolist()
            for i,v in zip(b,vals):scores[i]=v
            token_cost+=inp['input_ids'].numel()
    else:
        for batch in order:
            n=len(batch);cache=copy(ref);cache.layers=[]
            for layer in ref.layers:
                local=copy(layer)
                local.keys=layer.keys.expand(n,-1,-1,-1);local.values=layer.values.expand(n,-1,-1,-1)
                cache.layers.append(local)
            width=max(lengths[i] for i in batch);seq=[];mask=[]
            for i in batch:
                doc=passages[i]+model._suffix;pad=width-len(doc)
                seq.append(doc+[model._tokenizer.pad_token_id]*pad)
                mask.append([1]*(len(head)+len(doc))+[0]*pad)
            inp=torch.tensor(seq,device=model.device);att=torch.tensor(mask,device=model.device)
            hidden=core.model(input_ids=inp,attention_mask=att,past_key_values=cache,use_cache=True).last_hidden_state
            last=hidden[torch.arange(n,device=inp.device),[lengths[i]-1 for i in batch]]
            w=core.lm_head.weight[[model._no,model._yes]]
            vals=torch.nn.functional.linear(last,w).float().softmax(-1)[:,1].cpu().tolist()
            for i,v in zip(batch,vals):scores[i]=v
            token_cost+=inp.numel()
    model.pairs_scored+=len(scores)
    return scores,token_cost,compatible

def scored_views(model,query,texts,confidence,policy):
    import torch
    with model._lock,torch.inference_mode():
        model._load();head,tokens,offsets,lines,dialogue,weights,bigrams=prepare(model,query,texts)
        budget=policy['dialogue_tokens'] if dialogue else policy['record_tokens']
        if confidence>=.70:budget=max(1800,budget-320)
        sizes=list(map(len,tokens));tail=len(model._suffix)
        limit=model.max_length-len(head)-tail
        if limit<1:raise ValueError('query leaves no document capacity')
        # Account conservatively for unsupported caches before deciding how many tokens to admit.
        state=prefix_state(model,head)
        shared=shareable(state)
        effective_head=0 if shared else len(head)
        cap=min(limit,policy['max_width']);n=len(texts)
        while n:
            accepted=None
            for width in range(cap,0,-4):
                lens=[min(s,width)+tail+effective_head for s in sizes[:n]]
                cost=len(head)+sum(len(b)*max(lens[i] for i in b) for b in blocks(lens,model.batch_size))
                if cost<=budget and (width>=28 or n==1):accepted=width;break
            if accepted is not None:break
            n-=1
        if not n:raise ValueError('token budget cannot fit a single document')
        sep=model._tokenizer.encode('\n',add_special_tokens=False)
        pieces=[context_view(tokens[i],accepted,weights,bigrams,sep,offsets[i],lines[i],policy['share'] if dialogue else 0.) for i in range(n)]
        scores,cost,used=score_ids(model,head,pieces,state)
        if cost>budget:raise RuntimeError('actual forward exceeded the configured token budget')
        if not all(math.isfinite(s) and 0<=s<=1 for s in scores):raise RuntimeError('invalid neural probability')
        return scores,{'budget':budget,'padded_tokens':cost,'source_tokens':sum(sizes[:n]),'passage_tokens':sum(map(len,pieces)),
            'pairs':n,'width':accepted,'dialogue':dialogue,'excerpted':sum(len(p)<s for p,s in zip(pieces,sizes)),'shared_prefix':used}

def search(index,query,*,limit=10,allowed=None,policy):
    if type(limit) is not int or not 1<=limit<=index.candidate_limit:raise ValueError('invalid limit')
    scope=list(range(len(index.documents))) if allowed is None else list(allowed)
    if any(type(i) is not int or not 0<=i<len(index.documents) for i in scope) or len(scope)!=len(set(scope)):raise ValueError('invalid scope')
    if not scope or not chinese(query) or bucket(query)=='dated':
        return timeline_search(index,query,allowed=scope,limit=limit,policy={'plain':'direct','continuity':'direct'})
    text,base,probes,confidence=retrieve(index,query,scope)
    scores,tr=scored_views(index.reranker,text,[index.documents[i]['text'] for i in probes],confidence,policy)
    ordered=rerank(base,probes[:len(scores)],scores,policy['weight'])
    index.last_trace={**tr,'route':'expert-cascade','selected':'zh_evidence_cover','reranker_pairs':len(scores)}
    return [{**index.documents[i],'score':1/(p+1),'source':'chinese-evidence-memory'} for p,i in enumerate(ordered[:limit])]

class EvidenceBackend(BudgetBackend):
    def search(self,query,*,limit=10):
        if not chinese(query):return super().search(query,limit=limit)
        if self.index is None:self.index=self._build()
        return search(self.index,query,limit=min(limit,self.index.candidate_limit),policy=self.policy)

class EvidenceFactory(BudgetFactory):
    def _backends(self,documents):
        parent=KagLearnedFactory._backends(self,documents)['hybrid']
        self.last_backend=EvidenceBackend(parent._build,self.route_policy)
        return {'hybrid':self.last_backend}

def from_config(config,*,memory_profile='general'):
    if memory_profile in ('general','group_chat'):return KagLearnedFactory.from_config(config)
    if memory_profile!='personal_timeline':raise ValueError('unknown memory profile')
    if not isinstance(config,dict) or not config.get('policy_path'):raise ValueError('personal_timeline requires the 2.4.x expert policy_path')
    from moyuan_evidence_policy import POLICY
    factory=EvidenceFactory.from_config(config)
    if factory.experts is None:raise ValueError('calibrated experts required')
    factory.route_policy=dict(POLICY)
    return factory
