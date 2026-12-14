import copy
import importlib.util
import tempfile
from pathlib import Path
import unittest

from moyuan.cascade_retrieval import NumericalTrees
from moyuan.tree_runtime import FastNumericalTrees
from moyuan.expert_retrieval import ExpertMemoryIndex,EXPERT_FEATURES
from moyuan.adaptive_experts import ExpertPolicy,AdaptiveExpertIndex,EXPERT_ROUTES,all_orders
from moyuan.learned_memory import LearnedMemoryFactory
from test_learned_retrieval import FakeEmbedding,FakeReranker

AVAILABLE=all(importlib.util.find_spec(x) for x in ('numpy','jieba'))
def constant(v):return {'trees':[{'leaf_value':v}]}
def config(before='probe8',after='probe16'):
    return {'schema':1,'feature_names':list(EXPERT_FEATURES),'legacy':constant(0),'student':constant(0),'scorer':constant(0),
        'pre_router':[constant(int(m==before)) for m in EXPERT_ROUTES],
        'post_router':[constant(int(m==after)) for m in EXPERT_ROUTES],'cost':0,'margin':0}


@unittest.skipUnless(AVAILABLE,'optional numpy/jieba required')
class ExpertTests(unittest.TestCase):
    def test_compiled_tree_equivalence_at_thresholds_and_unbalanced_leaves(self):
        import numpy as np
        tree={'split_feature':0,'threshold':.5,'decision_type':'<=','left_child':{'leaf_value':2.3},
              'right_child':{'split_feature':1,'threshold':-1.,'decision_type':'<=',
                             'left_child':{'leaf_value':-3.7},'right_child':{'leaf_value':1.1}}}
        cfg={'trees':[tree,{'leaf_value':.34},copy.deepcopy(tree)]}
        rng=np.random.default_rng(12);x=np.vstack([rng.normal(size=(600,2)),[[.5,-1],[.5000000001,-1],[.6,-.9]]])
        slow=NumericalTrees(cfg,feature_count=2);fast=FastNumericalTrees(cfg,feature_count=2)
        np.testing.assert_allclose(slow.predict(x),fast.predict(x),atol=1e-12)
        self.assertEqual(fast.predict(x[:0]).shape,(0,))
        with self.assertRaises(ValueError):fast.predict([[float('nan'),0]])

    def test_neural_probe_expands_without_rescoring_first_eight(self):
        class Recorder(FakeReranker):
            def __init__(self):super().__init__();self.batches=[]
            def score(self,q,texts):self.batches.append(list(texts));return super().score(q,texts)
        model=Recorder();docs=[{'id':str(i),'text':'茶'+str(i)} for i in range(40)]
        index=AdaptiveExpertIndex(docs,FakeEmbedding(),model,experts=ExpertPolicy(config()))
        result=index.search('茶')
        self.assertEqual([len(b) for b in model.batches],[8,8]);self.assertEqual(index.last_trace['reranker_pairs'],16)
        self.assertEqual(len(set(model.seen)),16);self.assertEqual(len(result),10)

    def test_probe_can_reject_neural_ranking_and_cheap_path_uses_zero_pairs(self):
        docs=[{'id':str(i),'text':'茶'+str(i)} for i in range(20)]
        for before,after,count in [('probe8','legacy',8),('student','probe16',0)]:
            model=FakeReranker();index=AdaptiveExpertIndex(docs,FakeEmbedding(),model,experts=ExpertPolicy(config(before,after)))
            index.search('茶');self.assertEqual(len(model.seen),count)
            self.assertEqual(index.last_trace['selected'],'legacy' if count else 'student')

    def test_wide_direct_route_and_deferred_expansion_match_replay_without_duplicate_pairs(self):
        docs=[{'id':str(i),'text':'茶 water '+str(i)} for i in range(50)]
        for before,after in [('probe32_raw','student'),('probe24_fused','student'),('probe8','probe32_fused')]:
            model=FakeReranker();policy=ExpertPolicy(config(before,after));index=AdaptiveExpertIndex(docs,FakeEmbedding(),model,experts=policy)
            c=index.expert_candidates('茶');row={'indices':c['indices'],'ids':[docs[i]['id'] for i in c['indices']],
                'features':c['expert_features'],'plain':c['plain'][:32],'legacy':c['legacy_scores'],'student':policy.student.predict(c['expert_features'])}
            teacher=FakeReranker();pairs=dict(zip(c['indices'],teacher.score('茶',[docs[i]['text'] for i in c['indices']])))
            selected,count,_=policy.simulate(row,pairs);expected=all_orders(row,policy.scorer,pairs)[selected][:10]
            actual=index.search('茶')
            self.assertEqual([r['id'] for r in actual],expected)
            self.assertEqual(len(model.seen),count);self.assertEqual(len(model.seen),len(set(model.seen)))
            if before=='probe24_fused':self.assertEqual(count,24)

    def test_chinese_cap_and_regime_specific_router_do_not_expand_past_budget(self):
        cfg=config('probe32_raw','probe16');cfg['max_chinese_pairs']=8
        cfg['regime_routers']={'en_sequence':{'pre_router':config('probe24_fused')['pre_router'],
            'post_router':cfg['post_router'],'cost':0,'margin':0,'bias':[0.]*len(EXPERT_ROUTES)}}
        policy=ExpertPolicy(cfg);docs=[{'id':str(i),'text':'茶 water '+str(i)} for i in range(40)]
        model=FakeReranker();index=AdaptiveExpertIndex(docs,FakeEmbedding(),model,experts=policy)
        index.search('我喜欢喝什么茶');self.assertLessEqual(index.last_trace['reranker_pairs'],8)
        index.search('what drink do I like');self.assertEqual(index.last_trace['selected'],'probe24_fused')
        self.assertEqual(index.last_trace['reranker_pairs'],24)
        cfg['max_supported_sequence_document_log']=.01
        guarded=AdaptiveExpertIndex(docs,FakeEmbedding(),FakeReranker(),experts=ExpertPolicy(cfg))
        guarded.search('what drink do I like');self.assertEqual(guarded.last_trace['selected'],'probe32_raw')
        self.assertEqual(guarded.last_trace['reranker_pairs'],32)
        invalid=copy.deepcopy(cfg);invalid['regime_routers']['en_sequence']['bias'][0]=float('nan')
        with self.assertRaises(ValueError):ExpertPolicy(invalid)

    def test_authorized_features_do_not_observe_future_corpus_statistics(self):
        import numpy as np
        docs=[{'id':'a','text':'茶','metadata':{'speaker':'alice'}},{'id':'b','text':'水','metadata':{'speaker':'bob'}}]
        a=ExpertMemoryIndex(docs,FakeEmbedding(),legacy=FastNumericalTrees(constant(0),feature_count=24))
        b=ExpertMemoryIndex(docs+[{'id':'future','text':'secret '*1000,'metadata':{'speaker':'private'}}],FakeEmbedding(),legacy=a.legacy)
        left=a.expert_candidates('茶',query_vector=np.array([1,0]));right=b.expert_candidates('茶',allowed=[0,1],query_vector=np.array([1,0]))
        self.assertEqual(left['indices'],right['indices']);np.testing.assert_allclose(left['expert_features'],right['expert_features'])

    def test_observable_router_uses_query_and_probe_evidence_without_corpus_identity(self):
        import numpy as np
        from moyuan.route_features import pre_features_v2,post_features_v2,PRE_V2_COUNT,POST_V2_COUNT
        from moyuan.adaptive_experts import probe_order
        docs=[{'id':str(i),'text':'tea family work '+str(i),'metadata':{'chronological':False,'kind':'profile'}} for i in range(40)]
        policy=ExpertPolicy(config());index=AdaptiveExpertIndex(docs,FakeEmbedding(),FakeReranker(),experts=policy)
        c=index.expert_candidates('why tea');row={'query':'why tea','indices':c['indices'],'ids':[docs[i]['id'] for i in c['indices']],
            'features':c['expert_features'],'plain':c['plain'][:32],'legacy':c['legacy_scores'],'student':policy.student.predict(c['expert_features'])}
        first=pre_features_v2(row,policy.scorer)
        self.assertEqual(first.shape,(PRE_V2_COUNT,));self.assertEqual(first[82],1)
        changed={k:v for k,v in row.items() if not k.startswith('_')};changed.update(query='when tea',group='unseen',cluster='arbitrary',gold=['private'])
        second=pre_features_v2(changed,policy.scorer);self.assertEqual(second[82],0);self.assertEqual(second[84],1)
        other={k:v for k,v in row.items() if not k.startswith('_')};other.update(group='secret',gold=['other'])
        np.testing.assert_array_equal(first,pre_features_v2(other,policy.scorer))
        probes=probe_order(row)[:8];scores={i:.2 for i in probes};post=post_features_v2(row,policy.scorer,scores)
        self.assertEqual(post.shape,(POST_V2_COUNT,));self.assertTrue(np.isfinite(post).all())
        # Scores not yet observed must not affect the second decision.
        scores.update({i:.99 for i in row['indices'] if i not in probes})
        np.testing.assert_array_equal(post,post_features_v2(row,policy.scorer,scores))
        one={**row,'indices':row['indices'][:1],'ids':row['ids'][:1],'features':row['features'][:1],
             'plain':row['indices'][:1],'student':[0.],'legacy':[0.]}
        one={k:v for k,v in one.items() if not k.startswith('_')}
        self.assertTrue(np.isfinite(post_features_v2(one,policy.scorer,{one['indices'][0]:0.})).all())

    def test_structured_router_preserves_legacy_policy_and_online_replay(self):
        from moyuan.adaptive_experts import probe_order
        cfg=config('student','student')
        setting={'pre_router':config('probe8')['pre_router'],'post_router':config(after='probe8_raw')['post_router'],
                 'cost':0,'margin':0,'bias':[0.]*len(EXPERT_ROUTES)}
        cfg['structured_routers_v2']={'en_structured':setting};policy=ExpertPolicy(cfg)
        docs=[{'id':str(i),'text':'tea '+str(i),'metadata':{'chronological':False,'kind':'profile'}} for i in range(40)]
        model=FakeReranker();index=AdaptiveExpertIndex(docs,FakeEmbedding(),model,experts=policy)
        c=index.expert_candidates('why tea');row={'query':'why tea','indices':c['indices'],'ids':[docs[i]['id'] for i in c['indices']],
             'features':c['expert_features'],'plain':c['plain'][:32],'legacy':c['legacy_scores'],'student':policy.student.predict(c['expert_features'])}
        teacher=FakeReranker();scores=dict(zip(c['indices'],teacher.score('why tea',[docs[i]['text'] for i in c['indices']])))
        route,count,_=policy.simulate(row,scores)
        self.assertEqual([r['id'] for r in index.search('why tea')],all_orders(row,policy.scorer,scores)[route][:10])
        self.assertEqual(route,'probe8_raw');self.assertEqual(count,8);self.assertEqual(len(model.seen),8)
        for d in docs:d['metadata']['chronological']=True
        sequential=AdaptiveExpertIndex(docs,FakeEmbedding(),FakeReranker(),experts=policy)
        sequential.search('why tea');self.assertEqual(sequential.last_trace['selected'],'student')
        bad=copy.deepcopy(cfg);bad['structured_routers_v2']['en_sequence']=setting
        with self.assertRaises(ValueError):ExpertPolicy(bad)

    def test_neural_calibration_cannot_change_cheap_routes_or_sequential_memories(self):
        from moyuan.adaptive_experts import probe_order
        cfg=config('probe8','probe8');parent=ExpertPolicy(cfg)
        cfg['structured_probe_scorer']={'trees':[{'split_feature':44,'threshold':.5,'decision_type':'<=',
            'left_child':{'split_feature':61,'threshold':.5,'decision_type':'<=','left_child':{'leaf_value':1},'right_child':{'leaf_value':0}},
            'right_child':{'leaf_value':0}}]}
        policy=ExpertPolicy(cfg)
        for chronological in (False,True):
            docs=[{'id':str(i),'text':'tea '+str(i),'metadata':{'chronological':chronological}} for i in range(40)]
            index=AdaptiveExpertIndex(docs,FakeEmbedding(),FakeReranker(),experts=policy)
            c=index.expert_candidates('tea');row={'query':'tea','indices':c['indices'],'ids':[docs[i]['id'] for i in c['indices']],
                 'features':c['expert_features'],'plain':c['plain'][:32],'legacy':c['legacy_scores'],'student':policy.student.predict(c['expert_features'])}
            teacher=FakeReranker();scores=dict(zip(c['indices'],teacher.score('tea',[docs[i]['text'] for i in c['indices']])))
            old=all_orders(row,parent.scorer,scores);new=all_orders(row,policy.scorer,scores,policy.probe_scorer)
            for m in ('student','legacy','hybrid','calibrated','fixed32'):self.assertEqual(old[m],new[m])
            if chronological:self.assertEqual(old,new)
            else:self.assertNotEqual(old['probe8'],new['probe8'])
            self.assertEqual([r['id'] for r in index.search('tea')],new['probe8'][:10])

    def test_query_window_recovers_late_evidence_without_other_documents(self):
        text='speaker\n'+('ordinary background. '*180)+'IMPORTANT violet bicycle appointment Friday.'
        index=ExpertMemoryIndex([{'id':'a','text':text}],FakeEmbedding())
        window=index.rerank_text(0,'violet bicycle appointment')
        self.assertIn('violet bicycle',window);self.assertLess(len(window),2000)
        index.close();self.assertFalse(index._windows)

    def test_expert_service_preserves_identity_and_erases_all_caches(self):
        from moyuan import HumanMessage,MemoryService
        import time
        e=FakeEmbedding();r=FakeReranker();factory=LearnedMemoryFactory(e,r,configuration={'experts':config('probe8','student')})
        with tempfile.TemporaryDirectory() as temp:
            service=MemoryService(Path(temp)/'memory.db',adapter_factory=factory)
            try:
                service.ingest(HumanMessage('a','dm','alice','我喜欢茶',time.time()))
                service.ingest(HumanMessage('b','dm','bob','记住：私密蓝鲸咖啡',time.time()));service.drain()
                c=service.context('dm','alice','喜欢茶');self.assertGreater(c.count,0)
                self.assertFalse(any('蓝鲸' in s for s in e.seen+r.seen))
                self.assertEqual(factory.last_backend.index.last_trace['route'],'expert-cascade')
                service.forget('dm','alice');self.assertFalse(factory._snapshots)
                self.assertEqual(service.context('dm','alice','茶').count,0)
            finally:service.shutdown()


if __name__=='__main__':unittest.main()
