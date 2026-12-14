"""Model-backed hybrid retrieval, context retrieval and a fitted utility router.

Every route uses the same corpus and embedding weights. Models see only the
documents given by the host's authority gate. Labels are never runtime inputs.
"""
from collections import Counter,defaultdict
import json
import math
from pathlib import Path
import re


ROUTES=('hybrid','rerank','context')
FEATURE_NAMES=('bias','query_length','short','referential','explicit_user','numbers',
               'multi_clause','dense_gap','dense_top','overlap10','history_present',
               'recent_fraction','query_history_overlap','lexical_top','candidate_count')


def tokenize(text):
    import jieba
    return [x.lower() for x in jieba.lcut(text,HMM=False) if re.search(r'[\w\u4e00-\u9fff]',x)]


class BM25:
    def __init__(self,texts,k1=1.2,b=.75):
        import numpy as np
        self.n=len(texts);self.k1,self.b=k1,b
        self.lengths=np.zeros(self.n,dtype=np.float32)
        self.postings=defaultdict(list)
        for i,text in enumerate(texts):
            counts=Counter(tokenize(text));self.lengths[i]=sum(counts.values())
            for token,count in counts.items():self.postings[token].append((i,count))
        self.avg=max(float(self.lengths.mean()) if self.n else 0,1)
        self.idf={t:math.log(1+(self.n-len(p)+.5)/(len(p)+.5)) for t,p in self.postings.items()}

    def scores(self,query,allowed=None):
        import numpy as np
        out=np.zeros(self.n,dtype=np.float32)
        mask=np.ones(self.n,dtype=bool)
        if allowed is not None:
            mask[:]=False;mask[list(allowed)]=True
        total=int(mask.sum())
        if not total:return out
        average=max(float(self.lengths[mask].mean()),1)
        for token in set(tokenize(query)):
            values=self.postings.get(token)
            if not values:continue
            values=[p for p in values if mask[p[0]]]
            if not values:continue
            indices=np.array([p[0] for p in values]);tf=np.array([p[1] for p in values],dtype=np.float32)
            denom=tf+self.k1*(1-self.b+self.b*self.lengths[indices]/average)
            idf=math.log(1+(total-len(values)+.5)/(len(values)+.5))
            out[indices]+=idf*tf*(self.k1+1)/denom
        return out


def rank(values,allowed=None):
    import numpy as np
    indices=np.arange(len(values)) if allowed is None else np.asarray(allowed,dtype=np.int64)
    return indices[np.lexsort((indices,-np.asarray(values)[indices]))].tolist()


def rrf(rankings,*,weights=None,k=60,limit=None):
    weights=weights or [1.0]*len(rankings)
    totals=defaultdict(float)
    for ordered,weight in zip(rankings,weights):
        for place,identity in enumerate(ordered,1):totals[identity]+=weight/(k+place)
    out=sorted(totals,key=lambda identity:(-totals[identity],identity))
    return out if limit is None else out[:limit]


def query_with_context(query,recent):
    if not recent:return query
    # Only caller-authorized history may be supplied. Query remains first so
    # truncation never replaces the actual question with previous conversation.
    return query+'\n最近的对话（用于理解指代）：\n'+'\n'.join(recent[-4:])[-800:]


class UtilityRouter:
    """Ridge-predicted route utility, fitted offline on separate chat groups."""
    def __init__(self,configuration=None):
        self.config=configuration or {}
        if configuration:
            import numpy as np
            weights=np.asarray(configuration.get('weights'),dtype=float)
            if (configuration.get('feature_names')!=list(FEATURE_NAMES) or
                    weights.shape!=(len(FEATURE_NAMES),len(ROUTES)) or not np.isfinite(weights).all()):
                raise ValueError('incompatible/nonfinite routing policy')
            if configuration.get('routes')!=list(ROUTES):raise ValueError('incompatible routes')

    def choose(self,features):
        import numpy as np
        features=np.asarray(features,dtype=float)
        if features.shape!=(len(FEATURE_NAMES),) or not np.isfinite(features).all():
            raise ValueError('invalid routing features')
        if not self.config:return 'rerank'
        values=features@np.asarray(self.config['weights'])
        best=int(np.argmax(values))
        if values[best]-values[0]<float(self.config.get('gain_margin',0)):best=0
        return ROUTES[best]

    @classmethod
    def fit(cls,features,utilities,*,regularization=10,gain_margin=0):
        import numpy as np
        x,y=np.asarray(features,dtype=float),np.asarray(utilities,dtype=float)
        penalty=np.eye(x.shape[1])*regularization;penalty[0,0]=0
        weights=np.linalg.solve(x.T@x+penalty,x.T@y)
        return cls({'schema':1,'feature_names':list(FEATURE_NAMES),'routes':list(ROUTES),
                    'weights':weights.tolist(),'regularization':regularization,'gain_margin':gain_margin})


class LearnedMemoryIndex:
    def __init__(self,documents,embedding,reranker=None,*,vectors=None,router=None,
                 rrf_k=60,dense_weight=.5,candidate_limit=32):
        import numpy as np
        if type(candidate_limit) is not int or not 10<=candidate_limit<=256:raise ValueError('invalid candidate_limit')
        if not math.isfinite(float(dense_weight)) or not 0<=dense_weight<=1:raise ValueError('invalid dense_weight')
        self.documents=[dict(d) for d in documents]
        ids=[str(d['id']) for d in self.documents]
        if len(ids)!=len(set(ids)):raise ValueError('duplicate document id')
        if any(not isinstance(d.get('text'),str) or not d['text'].strip() for d in self.documents):raise ValueError('empty document')
        self.embedding,self.reranker=embedding,reranker
        self.router=router or UtilityRouter()
        self.rrf_k,self.dense_weight,self.candidate_limit=rrf_k,dense_weight,candidate_limit
        self.vectors=np.asarray(vectors if vectors is not None else embedding.encode_documents([d['text'] for d in self.documents]),dtype=np.float32)
        if self.vectors.ndim!=2 or len(self.vectors)!=len(self.documents) or not np.isfinite(self.vectors).all():raise ValueError('invalid vectors')
        self.bm25=BM25([d['text'] for d in self.documents])
        self.last_trace=None

    def retrieve(self,query,*,allowed=None,recent=None,query_vector=None,context_vector=None,include_context=True):
        import numpy as np
        allowed=list(range(len(self.documents))) if allowed is None else list(allowed)
        if any(type(i) is not int or i<0 or i>=len(self.documents) for i in allowed):raise ValueError('invalid allowed indices')
        recent=list(recent or [])
        if not allowed:return {'plain':[],'context':[],'features':[0.]*len(FEATURE_NAMES),'query':query,'context_query':query,'dense':[],'lexical':[]}
        q=query_vector if query_vector is not None else self.embedding.encode_queries([query])[0]
        dense=self.vectors@q;lexical=self.bm25.scores(query,allowed)
        dr=rank(dense,allowed);lr=[i for i in rank(lexical,allowed) if lexical[i]>0]
        w=self.dense_weight
        plain=rrf([dr[:256],lr[:256]],weights=[w,1-w],k=self.rrf_k)
        cq=query_with_context(query,recent)
        context=plain
        if recent and include_context:
            c=context_vector if context_vector is not None else self.embedding.encode_queries([cq])[0]
            cdr=rank(self.vectors@c,allowed);cl=self.bm25.scores(cq,allowed)
            clr=[i for i in rank(cl,allowed) if cl[i]>0]
            # A small recency candidate channel can recover short references.
            # All channels obey the same allowed set and final candidate cap.
            context=rrf([dr[:256],lr[:256],cdr[:256],clr[:256],allowed[-16:][::-1]],
                weights=[w,1-w,w*.7,(1-w)*.7,.15],k=self.rrf_k)
        latest=set(allowed[-20:]);qwords=set(tokenize(query));hwords=set(tokenize(' '.join(recent)))
        features=[1,min(len(query)/200,2),float(len(query)<35),
                  float(bool(re.search(r'这|那|它|他|她|刚才|之前|上次|还|怎么|什么',query))),
                  float(bool(re.search(r'user_\d|用户|谁',query))),min(len(re.findall(r'\d+',query))/5,1),
                  min(len(re.findall(r'[？?；;，,]',query))/8,1),
                  float(dense[dr[0]]-dense[dr[min(4,len(dr)-1)]]),float(dense[dr[0]]),
                  len(set(dr[:10])&set(lr[:10]))/10,float(bool(recent)),
                  len(set(plain[:10])&latest)/min(10,len(plain)),
                  len(qwords&hwords)/max(len(qwords),1),min(float(lexical[lr[0]])/30,3) if lr else 0,
                  min(len(allowed)/4000,2)]
        return {'plain':plain,'context':context,'features':features,'query':query,'context_query':cq,
                'dense':dr,'lexical':lr,'query_vector':q}

    def score_route(self,retrieval,route,*,contexts=None):
        if route not in ROUTES:raise ValueError('unknown route')
        ranking=retrieval['context' if route=='context' else 'plain'][:self.candidate_limit]
        if route=='hybrid' or not ranking:return ranking,[1/(i+1) for i in range(len(ranking))]
        if self.reranker is None:raise RuntimeError('trained reranker is required')
        query=retrieval['context_query' if route=='context' else 'query']
        texts=[(contexts or {}).get(i,self.documents[i]['text']) if route=='context' else self.documents[i]['text'] for i in ranking]
        scores=self.reranker.score(query,texts)
        if len(scores)!=len(ranking) or any(isinstance(s,bool) or not math.isfinite(float(s)) for s in scores):
            raise ValueError('invalid reranker scores')
        pairs=sorted(zip(ranking,scores),key=lambda p:(-p[1],p[0]))
        return [p[0] for p in pairs],[p[1] for p in pairs]

    def search(self,query,*,limit=10,recent=None,allowed=None,contexts=None,route=None):
        if type(limit) is not int or not 1<=limit<=self.candidate_limit:raise ValueError('invalid limit')
        retrieved=self.retrieve(query,allowed=allowed,recent=recent,include_context=False)
        chosen=route or self.router.choose(retrieved['features'])
        if chosen=='context' and recent and retrieved['plain']:
            retrieved=self.retrieve(query,allowed=allowed,recent=recent,query_vector=retrieved['query_vector'])
        ordered,scores=self.score_route(retrieved,chosen,contexts=contexts)
        self.last_trace={'route':chosen,'candidate_limit':self.candidate_limit,
                         'reranker_pairs':0 if chosen=='hybrid' else len(ordered),
                         'features':dict(zip(FEATURE_NAMES,retrieved['features']))}
        return [{**self.documents[i],'score':float(s),'source':'learned-'+chosen} for i,s in zip(ordered[:limit],scores[:limit])]

    def close(self):
        self.documents=[];self.vectors=None;self.bm25=None
