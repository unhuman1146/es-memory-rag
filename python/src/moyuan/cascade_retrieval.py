"""Causal candidate ranking and a budgeted local reranking cascade.

Only authorized documents enter the index. Adjacent-turn features are computed
inside the current allowed view; a future or vetoed turn cannot affect ranking.
Exported numerical trees need NumPy, not the training framework, at runtime.
"""
import math
import re

from .learned_retrieval import LearnedMemoryIndex, rank, rrf, tokenize


CANDIDATE_FEATURES = (
    'dense', 'lexical_relative', 'dense_reciprocal', 'lexical_reciprocal',
    'fusion_reciprocal', 'query_coverage', 'document_coverage', 'length',
    'age_fraction', 'age_log', 'speaker_in_query', 'query_length',
    'prev_dense', 'next_dense', 'window_dense_max', 'window_dense_mean',
    'prev_lexical', 'next_lexical', 'window_lexical_max', 'window_coverage',
    'dense_minus_window', 'lexical_absolute', 'is_recent', 'reference_query',
)
BUDGETS = (0, 12, 24, 32)


class NumericalTrees:
    """Strict, bounded evaluator for LightGBM numerical regression trees."""
    def __init__(self, config, *, feature_count):
        self.trees = config['trees']
        self.feature_count = feature_count
        if not isinstance(self.trees, list) or not 1 <= len(self.trees) <= 1024:
            raise ValueError('invalid tree count')
        def validate(node, depth=0):
            if depth > 32 or not isinstance(node, dict):
                raise ValueError('invalid tree structure')
            if 'leaf_value' in node:
                if not math.isfinite(float(node['leaf_value'])):raise ValueError('invalid leaf')
                return
            if (node.get('decision_type') != '<=' or type(node.get('split_feature')) is not int
                    or not 0 <= node['split_feature'] < feature_count
                    or not math.isfinite(float(node['threshold']))):
                raise ValueError('unsupported tree split')
            validate(node['left_child'], depth + 1);validate(node['right_child'], depth + 1)
        for tree in self.trees:validate(tree)

    def predict(self, features):
        import numpy as np
        x = np.asarray(features, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.feature_count or not np.isfinite(x).all():
            raise ValueError('invalid tree features')
        out = np.zeros(len(x), dtype=float)
        def visit(node, rows):
            if not len(rows):return
            if 'leaf_value' in node:
                out[rows] += node['leaf_value'];return
            left = x[rows, node['split_feature']] <= node['threshold']
            visit(node['left_child'], rows[left]);visit(node['right_child'], rows[~left])
        for tree in self.trees:visit(tree, np.arange(len(x)))
        return out


def export_trees(booster):
    return {'trees': [t['tree_structure'] for t in booster.dump_model()['tree_info']]}


def route_features(features, scores):
    import numpy as np
    x = np.asarray(features);s = np.asarray(scores)
    order = np.argsort(-s, kind='stable');top = order[:10]
    # A compact, label-free summary of candidate confidence and disagreement.
    return np.concatenate(([1., float(s[order[0]]), float(s[order[0]] - s[order[min(9,len(s)-1)]]),
                            float(np.std(s[:min(32,len(s))]))], x[top].mean(axis=0), x[order[0]]))


class CascadePolicy:
    def __init__(self, config):
        import numpy as np
        if config.get('schema') != 1 or config.get('feature_names') != list(CANDIDATE_FEATURES):
            raise ValueError('incompatible cascade policy')
        self.config = config
        self.student = NumericalTrees(config['student'], feature_count=len(CANDIDATE_FEATURES))
        self.router = [NumericalTrees(t, feature_count=4+2*len(CANDIDATE_FEATURES)) for t in config['router']]
        if len(self.router) != len(BUDGETS):raise ValueError('incompatible budget router')
        self.cost = float(config.get('cost', 0))
        self.blend = float(config.get('blend', 0))
        if not np.isfinite([self.cost,self.blend]).all() or self.cost<0 or not 0<=self.blend<=1:
            raise ValueError('invalid cascade calibration')

    def choose(self, features, scores):
        import numpy as np
        f = route_features(features, scores)[None,:]
        values = [tree.predict(f)[0] - self.cost*budget/32 for tree,budget in zip(self.router,BUDGETS)]
        return BUDGETS[int(np.argmax(values))]


class CascadeMemoryIndex(LearnedMemoryIndex):
    def __init__(self, *args, cascade=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.cascade = cascade
        self._tokens = [set(tokenize(d['text'])) for d in self.documents]

    def candidates(self, query, *, allowed=None, query_vector=None):
        import numpy as np
        allowed = list(range(len(self.documents))) if allowed is None else list(allowed)
        if (len(allowed)!=len(set(allowed)) or any(type(i) is not int or not 0<=i<len(self.documents) for i in allowed)):
            raise ValueError('invalid allowed indices')
        allowed.sort()
        if not allowed:return {'indices':[], 'features':np.empty((0,len(CANDIDATE_FEATURES))), 'plain':[]}
        q = query_vector if query_vector is not None else self.embedding.encode_queries([query])[0]
        dense = self.vectors @ q
        lexical = self.bm25.scores(query, allowed)
        dr = rank(dense, allowed);lr = [i for i in rank(lexical,allowed) if lexical[i]>0]
        plain = rrf([dr[:256],lr[:256]],weights=[self.dense_weight,1-self.dense_weight],k=self.rrf_k)
        positions = {i:p for p,i in enumerate(allowed)}
        adjacent = []
        for i in plain[:32]:
            p = positions[i]
            adjacent.extend(allowed[max(0,p-2):p+3])
        pool = list(dict.fromkeys(plain[:96]+adjacent))
        # A stable cap bounds CPU feature computation and student inference.
        pool = pool[:160]
        dpos={i:p for p,i in enumerate(dr)};lpos={i:p for p,i in enumerate(lr)};fpos={i:p for p,i in enumerate(plain)}
        maximum = max(float(lexical[lr[0]]) if lr else 0, 1e-8)
        words = set(tokenize(query));features=[]
        for i in pool:
            p=positions[i];near=allowed[max(0,p-2):p+3]
            before=allowed[p-1] if p else i;after=allowed[p+1] if p+1<len(allowed) else i
            window=set().union(*(self._tokens[j] for j in near))
            tokens=self._tokens[i];overlap=len(words&tokens);age=len(allowed)-1-p
            speaker=str(self.documents[i].get('metadata',{}).get('speaker',''))
            features.append([
                float(dense[i]),float(lexical[i])/maximum,1/(1+dpos[i]),1/(1+lpos[i]) if i in lpos else 0,
                1/(1+fpos[i]) if i in fpos else 0,overlap/max(len(words),1),overlap/max(len(tokens),1),min(len(tokens)/100,5),
                age/max(len(allowed),1),math.log1p(age)/10,float(bool(speaker) and speaker.lower() in query.lower()),min(len(query)/200,3),
                float(dense[before]),float(dense[after]),float(max(dense[near])),float(np.mean(dense[near])),
                float(lexical[before])/maximum,float(lexical[after])/maximum,float(max(lexical[near]))/maximum,
                len(words&window)/max(len(words),1),float(dense[i]-np.mean(dense[near])),min(float(lexical[i])/30,5),
                float(age<16),float(bool(re.search(r'这|那|它|他|她|之前|上次|what|when|who',query,re.I))),
            ])
        return {'indices':pool,'features':np.asarray(features,dtype=float),'plain':plain}

    @staticmethod
    def combine(indices, student, reranker_scores, budget, blend):
        import numpy as np
        order=sorted(range(len(indices)),key=lambda j:(-float(student[j]),indices[j]))
        if not budget:return [indices[j] for j in order]
        chosen=order[:budget]
        reranked=sorted(chosen,key=lambda j:(-float(reranker_scores[indices[j]]),indices[j]))
        # Rank fusion keeps calibration robust across languages and query types.
        fused=rrf([[indices[j] for j in reranked],[indices[j] for j in order]],weights=[1-blend,blend],k=10)
        return fused

    def search(self,query,*,limit=10,allowed=None,recent=None,contexts=None,route=None):
        if self.cascade is None:return super().search(query,limit=limit,allowed=allowed,recent=recent,contexts=contexts,route=route)
        if type(limit) is not int or not 1<=limit<=self.candidate_limit:raise ValueError('invalid limit')
        c=self.candidates(query,allowed=allowed)
        if not c['indices']:
            self.last_trace={'route':'cascade','reranker_pairs':0,'candidate_limit':self.candidate_limit};return []
        scores=self.cascade.student.predict(c['features'])
        budget=self.cascade.choose(c['features'],scores) if route is None else int(route)
        if budget not in BUDGETS:raise ValueError('unknown cascade budget')
        chosen=sorted(range(len(scores)),key=lambda j:(-float(scores[j]),c['indices'][j]))[:budget]
        pair_scores={}
        if chosen:
            if self.reranker is None:raise RuntimeError('trained reranker is required')
            values=self.reranker.score(query,[self.documents[c['indices'][j]]['text'] for j in chosen])
            if len(values)!=len(chosen) or any(isinstance(v,bool) or not math.isfinite(float(v)) for v in values):
                raise ValueError('invalid reranker scores')
            pair_scores={c['indices'][j]:v for j,v in zip(chosen,values)}
        order=self.combine(c['indices'],scores,pair_scores,budget,self.cascade.blend)
        self.last_trace={'route':'cascade','budget':budget,'reranker_pairs':len(chosen),'candidate_limit':len(c['indices'])}
        return [{**self.documents[i],'score':1/(p+1),'source':'learned-cascade'} for p,i in enumerate(order[:limit])]

    def close(self):
        self._tokens=[]
        super().close()
