"""Scope-gated real-model integration with the existing memory lifecycle."""
import json
import copy
import hashlib
import threading
from collections import OrderedDict
from pathlib import Path

from .adaptive_memory import AdaptiveMemoryAdapter
from .adaptive_retrieval import QueryRouter,RetrievalBudget,RetrievalPlan
from .learned_retrieval import LearnedMemoryIndex,UtilityRouter
from .cascade_retrieval import CascadeMemoryIndex,CascadePolicy
from .adaptive_experts import AdaptiveExpertIndex,ExpertPolicy


class _LearnedEntryRouter(QueryRouter):
    def plan(self,query):
        plan=super().plan(query)  # retain input validation
        return RetrievalPlan('hybrid',plan.query,'trained memory backend selects route by measured utility')


class _BoundBackend:
    def __init__(self,build):
        self._build=build
        self.index=None

    def search(self,query,*,limit=10):
        if self.index is None:self.index=self._build()
        docs=self.index.documents
        # These are authorized current memories in creation order, not private
        # raw messages from another user or a globally shared chat history.
        recent=[d['text'][:240] for d in docs[-4:]]
        contexts=None
        if not isinstance(self.index,CascadeMemoryIndex) and self.index.router.config:
            contexts={i:d['text']+'\n此前记忆：\n'+'\n'.join(p['text'][:240] for p in docs[max(0,i-2):i]) for i,d in enumerate(docs)}
        return self.index.search(query,limit=min(limit,self.index.candidate_limit),recent=recent,contexts=contexts)

    def close(self):
        if self.index is not None:self.index.close()
        self._build=None


class _LearnedMemoryAdapter(AdaptiveMemoryAdapter):
    mode = 'learned-local'

    def rerank(self,query,candidates):
        result=super().rerank(query,candidates)  # recheck current authority
        backend=next((b for b in reversed(self._owned_backends) if isinstance(b,_BoundBackend)),None)
        trace=backend.index.last_trace if backend and backend.index else None
        errors=any('error' in t for t in (self.last_result or {}).get('trace',[]))
        if trace and not errors:
            if trace['route']=='expert-cascade':
                result.update(status='ok',reason='trained experts selected '+trace['selected']+
                    '; neural pairs='+str(trace.get('reranker_pairs',0)),reranker_backend='adaptive-experts')
            elif trace['route'] in ('rerank','context') or trace.get('reranker_pairs',0)>0:
                result.update(status='ok',reason='trained reranking already completed during retrieval',
                              reranker_backend='qwen3-local-trained')
            else:
                result.update(reason='cascade selected student ranking without neural reranking' if trace['route']=='cascade'
                                     else 'utility router selected hybrid without reranking',
                              reranker_backend='cascade-student' if trace['route']=='cascade' else 'router-hybrid')
        else:
            result.update(reason='trained model unavailable; local lexical fallback',
                          reranker_backend='local-fallback')
        return result


class LearnedMemoryFactory:
    """Reuse weights and bounded, exact authorized corpus snapshots.

    Cache identity covers the full document and authority metadata, including
    revisions. Each request owns a shallow view and its own trace. Explicit
    forgetting clears all snapshots; current authority is still checked by
    AdaptiveMemoryAdapter after retrieval.
    """
    def __init__(self,embedding,reranker,*,configuration=None,max_documents=3000,cache_entries=4):
        self.embedding,self.reranker=embedding,reranker
        self.configuration=configuration or {}
        if 'experts' in self.configuration and any(k in self.configuration for k in ('cascade','policy')):
            raise ValueError('choose one routing policy')
        self.policy=UtilityRouter(self.configuration.get('policy'))
        self.cascade=CascadePolicy(self.configuration['cascade']) if 'cascade' in self.configuration else None
        self.experts=ExpertPolicy(self.configuration['experts']) if 'experts' in self.configuration else None
        self.parameters=self.configuration.get('parameters',{})
        self.max_documents=max_documents
        self.last_backend=None
        if type(cache_entries) is not int or not 0<=cache_entries<=8:raise ValueError('invalid snapshot cache size')
        self.cache_entries=cache_entries
        self._snapshots=OrderedDict()
        self._lock=threading.RLock()
        self.cache_hits=self.cache_misses=0

    @classmethod
    def from_config(cls,config):
        from .adapters.qwen3 import Qwen3Embedding,Qwen3Reranker
        allowed={'embedding_path','reranker_path','device','policy_path','max_documents','batch_size','max_length','cache_entries'}
        if not isinstance(config,dict) or set(config)-allowed:raise ValueError('unsupported learned configuration')
        device=config.get('device','cpu');length=config.get('max_length',512)
        embedding=Qwen3Embedding(config['embedding_path'],device=device,max_length=length,
                                 batch_size=config.get('batch_size',16))
        reranker=Qwen3Reranker(config['reranker_path'],device=device,max_length=length,
                               batch_size=config.get('batch_size',16))
        configuration={}
        if config.get('policy_path'):
            configuration=json.loads(Path(config['policy_path']).read_text(encoding='utf-8'))
        return cls(embedding,reranker,configuration=configuration,max_documents=config.get('max_documents',3000),
                   cache_entries=config.get('cache_entries',4))

    def _backends(self,documents):
        ordered=sorted(documents,key=lambda d:(d.get('metadata',{}).get('created_at',0),d['id']))
        def build():
            key=hashlib.sha256(json.dumps(ordered,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).digest()
            with self._lock:
                if key in self._snapshots:
                    self.cache_hits+=1;self._snapshots.move_to_end(key)
                    return copy.copy(self._snapshots[key])
                self.cache_misses+=1
                cls=CascadeMemoryIndex if self.cascade is not None else LearnedMemoryIndex
                kwargs={'cascade':self.cascade} if self.cascade is not None else {}
                if self.experts is not None:cls=AdaptiveExpertIndex;kwargs={'experts':self.experts}
                index=cls(ordered,self.embedding,self.reranker,router=self.policy,**kwargs,
                    **{k:v for k,v in self.parameters.items() if k in ('rrf_k','dense_weight','candidate_limit')})
                if not self.cache_entries:return index
                self._snapshots[key]=index
                while len(self._snapshots)>self.cache_entries:
                    _,old=self._snapshots.popitem(last=False);old.close()
                return copy.copy(index)
        self.last_backend=_BoundBackend(build)
        return {'hybrid':self.last_backend}

    def __call__(self,engine):
        # One model retrieval already includes its candidate/rerank budget;
        # the second controller round is reserved for local outage fallback.
        return _LearnedMemoryAdapter(engine,backend_factory=self._backends,max_documents=self.max_documents,
            router=_LearnedEntryRouter(),reference_backends=False,
            budget=RetrievalBudget(max_rounds=2,max_candidates=32,min_confidence=0))

    def forget(self,owner):
        # Vector cache has no raw text, but clear it too on explicit erasure.
        with self._lock:
            for index in self._snapshots.values():index.close()
            self._snapshots.clear()
            clear=getattr(self.embedding,'clear_cache',None)
            if callable(clear):clear()

    def close(self):
        with self._lock:
            self.forget(None)
            for model in (self.embedding,self.reranker):
                close=getattr(model,'close',None)
                if callable(close):close()
