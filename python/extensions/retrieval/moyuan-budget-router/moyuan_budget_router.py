"""Chinese personal-memory retrieval with a query-dependent neural budget."""
from math import isfinite
from moyuan.learned_retrieval import rank, rrf
from moyuan_chinese import chinese, query_parts
from moyuan_kag_learned import KagLearnedFactory
from moyuan_route3 import RoutedBackend, bucket, lexical_scores, search as timeline_search
from moyuan_session_router import SessionFactory

def retrieve(index, query, allowed):
    """Use the same scoped rankings for both estimating difficulty and scoring documents."""
    text = query_parts(query)[0] or query
    vector = index.embedding.encode_queries([text])[0]
    dense_scores = index.vectors @ vector
    lexical = lexical_scores(index, text, allowed)
    dense = rank(dense_scores, allowed)[:256]
    words = [i for i in rank(lexical, allowed)[:256] if lexical[i] > 0]
    base = rrf([dense, words], weights=[.62, .38], k=14)
    depth = min(5, len(dense))
    agreement = len(set(dense[:depth]) & set(words[:depth])) / depth
    both_first = bool(words and dense[0] == words[0])
    dense_gap = float(dense_scores[dense[0]] - dense_scores[dense[min(3,len(dense)-1)]])
    lexical_gap = (float(lexical[words[0]]-lexical[words[min(3,len(words)-1)]]) / max(float(lexical[words[0]]), 1e-8)) if words else 0.
    confidence = .45*agreement + .15*both_first + .24*max(0,min(dense_gap/.15,1)) + .16*max(0,min(lexical_gap,1))
    # Interleave high-quality fused results with dense-only and lexical-only candidates.
    probes = []
    for i in range(16):
        for ranking,position in ((base,2*i),(base,2*i+1),(dense,i),(words,i)):
            if position<len(ranking) and ranking[position] not in probes:
                probes.append(ranking[position])
        if len(probes)>=16:break
    return text,base,probes[:16],confidence

def budget(confidence, policy):
    if confidence>=policy['easy']:return 4
    if confidence>=policy['medium']:return 8
    return 16

def rerank(base, probes, scores, weight):
    """Order the probed prefix with neural and fused ranks; preserve the unprobed tail."""
    if len(scores)!=len(probes) or any(not isfinite(float(s)) or not 0<=s<=1 for s in scores):
        raise ValueError('invalid neural scores')
    if not probes:return base
    neural = sorted(range(len(probes)),key=lambda j:(-float(scores[j]),j))
    wanted = set(probes)
    if weight >= 1:
        mixed = [probes[j] for j in neural]
    else:
        mixed = rrf([[probes[j] for j in neural],[i for i in base if i in wanted]],weights=[weight,1-weight],k=4)
    # Keep the remaining tail in its original order, promoting at most the probed items.
    return mixed+[i for i in base if i not in wanted]

def search(index, query, *, limit=10, allowed=None, policy):
    if type(limit) is not int or not 1<=limit<=index.candidate_limit:
        raise ValueError('invalid limit')
    current = list(range(len(index.documents))) if allowed is None else list(allowed)
    if any(type(i) is not int or not 0<=i<len(index.documents) for i in current) or len(set(current))!=len(current):
        raise ValueError('invalid scope')
    if not current or not chinese(query) or bucket(query)=='dated':
        return timeline_search(index,query,allowed=current,limit=limit,policy={'plain':'direct','continuity':'direct'})
    text,base,probes,confidence = retrieve(index,query,current)
    cap = budget(confidence,policy)
    subset = probes[:cap]
    scores = index.reranker.score(text,[index.rerank_text(i,text) for i in subset])
    ordered = rerank(base,subset,scores,policy['weight'])
    index.last_trace = {'route':'expert-cascade','selected':'zh_budget_'+str(cap),'confidence':confidence,
                        'budget':cap,'reranker_pairs':len(subset)}
    return [{**index.documents[i],'score':1/(j+1),'source':'chinese-budget-router'} for j,i in enumerate(ordered[:limit])]

class BudgetBackend(RoutedBackend):
    def search(self, query, *,limit=10):
        if not chinese(query):return super().search(query,limit=limit)
        if self.index is None:self.index=self._build()
        return search(self.index,query,limit=min(limit,self.index.candidate_limit),policy=self.policy)

class BudgetFactory(SessionFactory):
    def _backends(self,documents):
        parent=KagLearnedFactory._backends(self,documents)['hybrid']
        self.last_backend=BudgetBackend(parent._build,self.route_policy)
        return {'hybrid':self.last_backend}

def from_config(config, *, memory_profile='general'):
    if memory_profile in ('general','group_chat'):return KagLearnedFactory.from_config(config)
    if memory_profile!='personal_timeline':raise ValueError('unknown memory profile')
    from moyuan_budget_policy import POLICY
    factory=BudgetFactory.from_config(config)
    factory.route_policy=dict(POLICY)
    return factory
