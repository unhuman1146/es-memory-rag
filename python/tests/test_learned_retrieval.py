import importlib.util
import tempfile
from pathlib import Path
import unittest

from moyuan import HumanMessage,MemoryService
from moyuan.learned_memory import LearnedMemoryFactory
from moyuan.learned_retrieval import BM25,LearnedMemoryIndex,UtilityRouter,FEATURE_NAMES


AVAILABLE=all(importlib.util.find_spec(x) for x in ('numpy','jieba'))


class FakeEmbedding:
    def __init__(self):self.seen=[];self.cleared=False
    def encode_documents(self,texts):
        import numpy as np
        self.seen.extend(texts)
        return np.array([[1,0] if '茶' in t else [0,1] for t in texts],dtype=float).reshape(-1,2)
    def encode_queries(self,texts):return self.encode_documents(texts)
    def clear_cache(self):self.cleared=True


class FakeReranker:
    def __init__(self):self.seen=[]
    def score(self,query,texts):
        self.seen.extend(texts)
        return [.95 if '茶' in t else .1 for t in texts]


@unittest.skipUnless(AVAILABLE,'optional numpy/jieba required for learned retrieval')
class LearnedTests(unittest.TestCase):
    def test_future_corpus_does_not_change_allowed_bm25_statistics(self):
        import numpy as np
        texts=['喜欢喝茶和读书','每天喝水']
        a=BM25(texts).scores('喝茶')
        b=BM25(texts+['喝茶']*100).scores('喝茶',allowed=[0,1])
        np.testing.assert_allclose(a,b[:2]);self.assertEqual(float(b[2:].sum()),0)

    def test_every_candidate_route_obeys_temporal_allowed_set(self):
        docs=[{'id':str(i),'text':t} for i,t in enumerate(['我喜欢茶','我喜欢咖啡','未来的秘密茶'])]
        index=LearnedMemoryIndex(docs,FakeEmbedding(),FakeReranker())
        for route in ('hybrid','rerank','context'):
            rows=index.search('茶',allowed=[0,1],recent=['喝什么'],route=route)
            self.assertNotIn('2',{x['id'] for x in rows})

    def test_reranking_preserves_original_provenance(self):
        docs=[{'id':'a','text':'我喜欢茶','metadata':{'memory_id':'a','revision':4,'owner':'alice','source_ids':['human-1']}}]
        row=LearnedMemoryIndex(docs,FakeEmbedding(),FakeReranker()).search('茶')[0]
        self.assertEqual(row['metadata'],docs[0]['metadata'])
        self.assertEqual(row['source'],'learned-rerank')

    def test_router_learns_utility_and_roundtrips_without_labels(self):
        import numpy as np
        x=np.zeros((20,len(FEATURE_NAMES)));x[:,0]=1;x[:,1]=np.arange(20)/20
        y=np.column_stack([1-x[:,1],x[:,1],x[:,1]*.1])
        router=UtilityRouter.fit(x,y,regularization=.01)
        self.assertEqual(router.choose(x[0]),'hybrid')
        self.assertEqual(router.choose(x[-1]),'rerank')
        self.assertEqual(UtilityRouter(router.config).choose(x[-1]),'rerank')
        bad=dict(router.config);bad['weights']=[[float('nan')]*3]*len(FEATURE_NAMES)
        with self.assertRaises(ValueError):UtilityRouter(bad)

    def test_no_hash_encoder_fallback_or_implicit_remote_model(self):
        from moyuan.adapters.qwen3 import Qwen3Embedding,Qwen3Reranker
        for cls in (Qwen3Embedding,Qwen3Reranker):
            with self.assertRaises(ValueError):cls('not-a-local-model')

    def test_model_factory_receives_only_current_authorized_memory(self):
        embedding,reranker=FakeEmbedding(),FakeReranker()
        factory=LearnedMemoryFactory(embedding,reranker)
        with tempfile.TemporaryDirectory() as tmp:
            service=MemoryService(Path(tmp)/'memory.db',adapter_factory=factory,clock=lambda:1794800000)
            try:
                service.ingest(HumanMessage('a','dm','alice','我喜欢茶',1794800000))
                service.ingest(HumanMessage('b','dm','bob','记住：乙的私人密码是蓝鲸',1794800001))
                service.drain()
                context=service.context('dm','alice','我喜欢什么茶')
                self.assertGreater(context.count,0)
                self.assertFalse(any('蓝鲸' in x for x in embedding.seen+reranker.seen))
                service.forget('dm','alice');self.assertTrue(embedding.cleared)
                self.assertEqual(service.context('dm','alice','茶').count,0)
            finally:service.shutdown()

    def test_model_outage_has_real_local_fallback(self):
        class Offline(FakeEmbedding):
            def encode_documents(self,texts):raise RuntimeError('offline')
        with tempfile.TemporaryDirectory() as tmp:
            service=MemoryService(Path(tmp)/'memory.db',adapter_factory=LearnedMemoryFactory(Offline(),FakeReranker()))
            try:
                import time
                service.ingest(HumanMessage('a','dm','alice','我喜欢茶',time.time()))
                service.drain()
                self.assertGreater(service.context('dm','alice','喜欢茶').count,0)
            finally:service.shutdown()

    def test_low_model_scores_do_not_trigger_an_extra_model_round(self):
        class LowScores(FakeReranker):
            def __init__(self):super().__init__();self.calls=0
            def score(self,query,texts):
                self.calls+=1
                return [.2]*len(texts)
        model=LowScores()
        with tempfile.TemporaryDirectory() as tmp:
            factory=LearnedMemoryFactory(FakeEmbedding(),model)
            service=MemoryService(Path(tmp)/'memory.db',adapter_factory=factory)
            try:
                import time
                service.ingest(HumanMessage('a','dm','alice','我喜欢茶',time.time()))
                service.drain()
                service.context('dm','alice','喜欢茶')
                self.assertEqual(model.calls,1)
            finally:service.shutdown()


if __name__=='__main__':unittest.main()
