import copy
import importlib.util
import unittest

from moyuan.cascade_retrieval import (CascadeMemoryIndex,CascadePolicy,NumericalTrees,CANDIDATE_FEATURES)
from moyuan.learned_memory import LearnedMemoryFactory
from test_learned_retrieval import FakeEmbedding,FakeReranker


def constant(value):return {'trees':[{'leaf_value':value}]}


def policy(budget_index=1):
    return CascadePolicy({'schema':1,'feature_names':list(CANDIDATE_FEATURES),
        'student':{'trees':[{'split_feature':0,'threshold':.5,'decision_type':'<=',
                            'left_child':{'leaf_value':0},'right_child':{'leaf_value':1}}]},
        'router':[constant(int(i==budget_index)) for i in range(4)],'cost':0,'blend':.2})


AVAILABLE=all(importlib.util.find_spec(x) for x in ('numpy','jieba'))


@unittest.skipUnless(AVAILABLE,'optional numpy/jieba required')
class CascadeTests(unittest.TestCase):
    def test_future_or_forbidden_messages_cannot_change_candidate_features(self):
        import numpy as np
        docs=[{'id':str(i),'text':t,'metadata':{'speaker':'小林'}} for i,t in enumerate(['喜欢喝茶','每天喝水','喝茶喝茶喝茶秘密'])]
        a=CascadeMemoryIndex(docs[:2],FakeEmbedding(),vectors=np.array([[1,0],[0,1]]))
        b=CascadeMemoryIndex(docs,FakeEmbedding(),vectors=np.array([[1,0],[0,1],[99,99]]))
        ar=a.candidates('小林喝茶',query_vector=np.array([1,0]))
        br=b.candidates('小林喝茶',allowed=[0,1],query_vector=np.array([1,0]))
        self.assertEqual(ar['indices'],br['indices']);np.testing.assert_allclose(ar['features'],br['features'])
        # Removing an interior unauthorized turn gives the same allowed view.
        c=CascadeMemoryIndex([docs[0],docs[2]],FakeEmbedding(),vectors=np.array([[1,0],[99,99]]))
        cr=c.candidates('喝茶',query_vector=np.array([1,0]))
        dr=b.candidates('喝茶',allowed=[0,2],query_vector=np.array([1,0]))
        np.testing.assert_allclose(cr['features'],dr['features'])

    def test_budget_controls_real_pairs_and_encodes_only_one_query(self):
        e,r=FakeEmbedding(),FakeReranker()
        docs=[{'id':str(i),'text':'茶'+str(i)} for i in range(40)]
        index=CascadeMemoryIndex(docs,e,r,cascade=policy())
        before=len(e.seen)
        results=index.search('茶',recent=['这是不需要编码的上下文'])
        self.assertEqual(len(e.seen)-before,1)
        self.assertEqual(len(r.seen),12)
        self.assertEqual(len(results),10)
        self.assertEqual(index.last_trace['budget'],12)
        self.assertEqual(len({x['id'] for x in results}),10)

    def test_student_route_works_without_reranker_and_preserves_metadata(self):
        docs=[{'id':'a','text':'茶','metadata':{'owner':'alice','revision':3}}]
        index=CascadeMemoryIndex(docs,FakeEmbedding(),cascade=policy(0))
        row=index.search('茶')[0]
        self.assertEqual(row['metadata'],docs[0]['metadata'])
        self.assertEqual(index.last_trace['reranker_pairs'],0)
        with self.assertRaises(RuntimeError):index.search('茶',route=12)

    def test_tree_rejects_nonfinite_features_and_unsupported_splits(self):
        import numpy as np
        tree=NumericalTrees(constant(1),feature_count=1)
        with self.assertRaises(ValueError):tree.predict([[float('nan')]])
        with self.assertRaises(ValueError):tree.predict([[0,1]])
        invalid={'trees':[{'split_feature':1,'threshold':1,'decision_type':'<=',
                          'left_child':{'leaf_value':1},'right_child':{'leaf_value':0}}]}
        with self.assertRaises(ValueError):NumericalTrees(invalid,feature_count=1)

    def test_authorized_snapshot_cache_revision_eviction_and_forget(self):
        e=FakeEmbedding();factory=LearnedMemoryFactory(e,FakeReranker(),cache_entries=1)
        docs=[{'id':'a','text':'茶','metadata':{'owner':'alice','revision':1}}]
        first=factory._backends(docs)['hybrid'];first.search('茶');first.close()
        self.assertEqual(first.index.documents,[])
        again=factory._backends(copy.deepcopy(docs))['hybrid'];again.search('茶')
        self.assertEqual(factory.cache_hits,1)
        changed=copy.deepcopy(docs);changed[0]['metadata']['revision']=2;changed[0]['text']='新茶'
        newer=factory._backends(changed)['hybrid'];newer.search('茶')
        self.assertEqual(factory.cache_misses,2);self.assertEqual(len(factory._snapshots),1)
        # Eviction must not clear a request's still-live document view.
        self.assertEqual(again.index.documents[0]['metadata']['revision'],1)
        newer.close();again.close();factory.forget('alice')
        self.assertFalse(factory._snapshots);self.assertTrue(e.cleared)
        factory.close()

    def test_explicit_fixed_rerank_does_not_encode_context_query(self):
        from moyuan.learned_retrieval import LearnedMemoryIndex
        e=FakeEmbedding();index=LearnedMemoryIndex([{'id':'a','text':'茶'}],e,FakeReranker())
        before=len(e.seen);index.search('茶',recent=['过去的对话'],route='rerank')
        self.assertEqual(len(e.seen)-before,1)


if __name__=='__main__':unittest.main()
