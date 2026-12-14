"""Carry authenticated event session identifiers into the live authorized projection."""
from moyuan.adaptive_retrieval import RetrievalBudget
from moyuan.learned_memory import _LearnedEntryRouter
from moyuan.version import __version__
from moyuan_kag_learned import KagLearnedAdapter,KagLearnedFactory
from moyuan_adaptive_zh import AdaptiveFactory

class SessionAdapter(KagLearnedAdapter):
    def _documents(self):
        docs=super()._documents()
        keys=sorted({s for d in docs for s in d['metadata'].get('source_ids',[]) if isinstance(s,str)})
        labels={}
        for offset in range(0,len(keys),200):
            ids=keys[offset:offset+200];bindings=','.join('?' for _ in ids)
            sql=("SELECT key, json_extract(payload,'$.scope'), json_extract(payload,'$.session') "
                 "FROM my_inbox WHERE owner=? AND status='done' AND origin='human' AND json_valid(payload) "
                 "AND key IN ("+bindings+")")
            for key,scope,session in self.engine.db.execute(sql,(self.owner,*ids)):
                if isinstance(scope,str) and scope and isinstance(session,str) and 0<len(session)<=512:
                    labels[key]=(scope,session)
        for doc in docs:
            meta=doc['metadata'];ids=meta.get('source_ids',[])
            if not ids or not all(s in labels for s in ids):continue
            verified={labels[s] for s in ids}
            if len(verified)==1:meta['thread'],meta['session']=next(iter(verified))
        return docs

class SessionFactory(AdaptiveFactory):
    def __call__(self,engine):
        if __version__!='2.4.7':raise ValueError('requires Moyuan 2.4.7')
        return SessionAdapter(engine,backend_factory=self._backends,max_documents=self.max_documents,
            router=_LearnedEntryRouter(),reference_backends=False,budget=RetrievalBudget(max_rounds=2,max_candidates=32,min_confidence=0))

def from_config(config,*,memory_profile='general'):
    if memory_profile in ('general','group_chat'):return KagLearnedFactory.from_config(config)
    if memory_profile!='personal_timeline':raise ValueError('unknown memory profile')
    from moyuan_adaptive_zh_policy import POLICY
    factory=SessionFactory.from_config(config);factory.route_policy=POLICY.copy();return factory

