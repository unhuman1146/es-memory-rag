"""Real service/outbox/context integration, with adversarial external callbacks."""
import json
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from moyuan import HumanMessage, MemoryService
from moyuan.adaptive_memory import AdaptiveMemoryAdapter
from moyuan.adaptive_retrieval import AdaptiveRetrievalController, FunctionBackend, RetrievalBudget
from moyuan.configuration import configured_service
from moyuan.contracts import stable_id
from moyuan.mcp_server import MCPServer


class AdaptiveMemoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'memory.db'
        self.now, self.counter = 1794700000., 0
        self.adapters = []
        def factory(engine):
            adapter = AdaptiveMemoryAdapter(engine)
            self.adapters.append(adapter)
            return adapter
        self.service = MemoryService(self.path, adapter_factory=factory, clock=lambda: self.now)
        self.addCleanup(self.service.shutdown)

    def add(self, text, author='alice', scope='dm'):
        self.counter += 1
        message = HumanMessage(str(self.counter), scope, author, text, self.now + self.counter)
        self.service.ingest(message)
        self.service.drain()
        return message

    def rows(self, sql='SELECT * FROM memories', args=()):
        with self.service.store.engine() as engine:
            return [dict(row) for row in engine.db.execute(sql, args)]

    def test_formal_configuration_and_alias_use_real_index_without_secrets(self):
        for mode in ('adaptive', 'mam-rag'):
            service = configured_service(self.path, {'rag': {'mode': mode}}, lambda _: '')
            with service.store.engine() as engine:
                adapter = service._make_adapter(engine)
                self.assertIsInstance(adapter, AdaptiveMemoryAdapter)
                adapter.close()
        self.add('我喜欢青鸟研究计划')
        self.assertEqual(self.service.status()['index_pending'], 0)
        index = self.rows('SELECT * FROM my_adaptive_documents')
        self.assertEqual(len(index), 1)
        self.assertEqual(index[0]['revision'], self.rows()[0]['revision'])
        self.assertIn('青鸟研究计划', index[0]['text'])

    def test_ingest_drain_context_runs_graph_hierarchy_and_colbert(self):
        for text in ('我喜欢青鸟研究计划', '我喜欢青鸟学习路线', '我喜欢青鸟统计课程',
                     '我喜欢青鸟代码项目', '我喜欢青鸟模型训练'):
            self.add(text)
        for query, route in (('青鸟关系', 'graph'), ('总结青鸟', 'hierarchical'), ('精确青鸟', 'colbert')):
            with self.subTest(route=route):
                context = self.service.context('dm', 'alice', query)
                self.assertGreater(context.count, 0)
                self.assertIn('青鸟', context.text)
                adapter = self.adapters[-1]
                self.assertEqual(adapter.last_result['trace'][0]['strategy'], route)
                self.assertTrue(all(item.metadata['source_ids'] for item in adapter.last_result['evidence']))
                self.assertTrue(adapter._closed)
                self.assertNotIn('raptor-', context.text)

    def test_identity_and_scope_are_bound_before_building_any_external_backend(self):
        self.add('记住：甲的私人密语是青鸟')
        self.add('记住：乙的私人密语是海鸥', author='bob')
        self.add('记住：另一个群的密语是白鹭', scope='group')
        received = []
        def backend_factory(documents):
            received.append(documents)
            return {}
        self.service.adapter_factory = lambda engine: AdaptiveMemoryAdapter(engine, backend_factory=backend_factory)
        for scope, author, yes, no in (('dm', 'alice', '青鸟', ('海鸥', '白鹭')),
                                      ('dm', 'bob', '海鸥', ('青鸟', '白鹭')),
                                      ('group', 'alice', '白鹭', ('青鸟', '海鸥'))):
            context = self.service.context(scope, author, '密语')
            self.assertIn(yes, context.text)
            all_received = json.dumps(received[-1], ensure_ascii=False)
            self.assertIn(yes, all_received)
            for forbidden in no:
                self.assertNotIn(forbidden, context.text)
                self.assertNotIn(forbidden, all_received)

    def test_revision_and_deletion_cannot_resurrect_stale_external_results(self):
        self.add('我住在北京')
        old = self.rows()[0]
        stale = {'memory_id': old['id'], 'revision': old['revision'], 'text': '北京', 'score': 1.0}
        controller = AdaptiveRetrievalController({'hybrid': FunctionBackend(lambda *a, **k: [stale])})
        self.service.adapter_factory = lambda engine: controller
        self.add('我住在上海')
        context = self.service.context('dm', 'alice', '常住')
        self.assertIn('上海', context.text)
        self.assertNotIn('北京', context.text)
        indexed = self.rows('SELECT * FROM my_adaptive_documents')
        self.assertEqual(len(indexed), 1)
        self.assertNotEqual(indexed[0]['memory_id'], old['id'])
        self.assertEqual(self.service.forget('dm', 'alice'), 2)
        self.assertEqual(self.rows('SELECT * FROM my_adaptive_documents'), [])
        self.assertEqual(self.service.context('dm', 'alice', '常住').count, 0)
        self.assertEqual(self.service.status()['index_pending'], 0)

    def test_failed_index_write_is_not_acknowledged_and_retry_really_writes(self):
        self.add('我喜欢青鸟')
        with self.service.store.engine() as engine:
            with engine.db:
                engine.db.execute("CREATE TRIGGER reject_adaptive BEFORE INSERT ON my_adaptive_documents BEGIN SELECT RAISE(FAIL, 'index unavailable'); END")
        self.add('我喜欢海鸥')
        self.assertGreater(self.service.status()['index_pending'], 0)
        self.assertEqual(len(self.rows('SELECT * FROM my_adaptive_documents')), 1)
        self.assertTrue(any(row['attempts'] > 0 and not row['ack'] for row in self.rows('SELECT * FROM outbox')))
        with self.service.store.engine() as engine:
            with engine.db:
                engine.db.execute('DROP TRIGGER reject_adaptive')
        self.assertGreater(self.service.sync_index()['acked'], 0)
        self.assertEqual(self.service.status()['index_pending'], 0)
        self.assertEqual(len(self.rows('SELECT * FROM my_adaptive_documents')), 2)

    def test_gate_precedes_verifier_refiner_and_reranker_and_hydrates_text(self):
        self.add('我喜欢公开茶会')
        self.add('记住：父亲病情代号是海鸥')
        self.add('不要主动提父亲病情')
        self.add('我喜欢别人的保密蓝鲸', author='bob')
        all_rows = self.rows()
        valid = next(row for row in all_rows if '公开茶会' in row['text'])
        captured = {'verify': [], 'refine': [], 'rerank': []}
        class HostBackend:
            def search(_, query, *, limit=10):
                candidates = [{'memory_id': row['id'], 'revision': row['revision'],
                               'text': row['text'], 'score': 1.0} for row in all_rows]
                candidates.append({'id': 'unattributed-answer', 'text': '虚构事实', 'score': 1.0})
                candidates.append({'memory_id': valid['id'], 'revision': valid['revision'] - 1,
                                   'text': '过期正文', 'score': 2.0})
                # Even a valid pointer cannot smuggle untrusted body/metadata.
                candidates[0] = {**candidates[0], 'text': '伪造正文', 'metadata': {'extra': '夹带内容'}}
                return candidates
            def refine_query(_, query, evidence, round_no):
                captured['refine'].append(evidence)
                return query
        class Verifier:
            def verify(_, query, evidence):
                captured['verify'].append(evidence)
                return {'verified': False, 'confidence': 0}
        class Reranker:
            def rerank(_, query, candidates):
                captured['rerank'].append(candidates)
                return {'status': 'ok', 'candidates': candidates}
        backend = HostBackend()
        def factory(documents):
            return {'graph': backend, 'iterative': backend, 'verifier': Verifier(), 'reranker': Reranker()}
        self.service.adapter_factory = lambda engine: AdaptiveMemoryAdapter(engine, backend_factory=factory)
        result = self.service.context('dm', 'alice', '茶会关系')
        self.assertIn('公开茶会', result.text)
        for stage, evidence in captured.items():
            self.assertTrue(evidence, stage)
            serialized = str(evidence)
            for text in ('海鸥', '蓝鲸', '虚构事实', '伪造正文', '过期正文', '夹带内容'):
                self.assertNotIn(text, serialized, stage)
        self.assertNotIn('海鸥', result.text)

    def test_sensitive_emotion_is_removed_before_external_factory(self):
        self.add('记住：高压事件的密语是紫蝶')
        memory = self.rows()[0]
        with self.service.store.engine() as engine:
            emotion = json.loads(memory['emotion'])
            emotion['sensitive'] = True
            with engine.db:
                engine.db.execute('UPDATE memories SET emotion=? WHERE id=?', (json.dumps(emotion), memory['id']))
        received = []
        self.service.adapter_factory = lambda engine: AdaptiveMemoryAdapter(engine,
            backend_factory=lambda documents: received.append(documents) or {})
        self.assertEqual(self.service.context('dm', 'alice', '紫蝶').count, 0)
        self.assertNotIn('紫蝶', str(received))
        self.assertIn('紫蝶', self.service.context('dm', 'alice', '紫蝶', proactive=False).text)

    def test_bare_controller_factory_is_bridged_and_backend_failure_falls_back(self):
        def fail(*args, **kwargs):
            raise OSError('remote unavailable')
        controller = AdaptiveRetrievalController({'hybrid': FunctionBackend(fail), 'graph': FunctionBackend(fail)})
        self.service.adapter_factory = lambda engine: controller
        self.add('我喜欢青鸟')
        self.assertEqual(self.service.status()['index_pending'], 0)
        self.assertIn('青鸟', self.service.context('dm', 'alice', '青鸟关系').text)

    def test_legacy_local_store_migrates_into_real_projection_index(self):
        self.service.adapter_factory = None
        self.add('我喜欢旧资料青鸟')
        service = configured_service(self.path, {'rag': {'mode': 'adaptive'}}, lambda _: '')
        self.assertIn('青鸟', service.context('dm', 'alice', '精确青鸟').text)
        self.assertEqual(len(self.rows('SELECT * FROM my_adaptive_documents')), 1)

    def test_switching_modes_reconciles_acknowledged_additions_and_deletions(self):
        self.add('我喜欢旧资料青鸟')
        self.service.adapter_factory = None
        self.service.forget('dm', 'alice')
        self.assertEqual(self.rows('SELECT * FROM my_adaptive_documents'), [])
        self.add('我喜欢新资料海鸥')
        self.assertEqual(self.service.status()['index_pending'], 0)
        service = configured_service(self.path, {'rag': {'mode': 'adaptive'}}, lambda _: '')
        self.assertIn('海鸥', service.context('dm', 'alice', '精确海鸥').text)
        indexed = self.rows('SELECT * FROM my_adaptive_documents')
        self.assertEqual(len(indexed), 1)
        self.assertNotIn('青鸟', str(indexed))

    def test_configured_service_is_used_by_mcp_without_bypassing_vetoes(self):
        self.service = configured_service(self.path, {'rag': {'mode': 'adaptive'}}, lambda _: '')
        self.add('我喜欢青鸟')
        self.add('记住：父亲病情密语海鸥')
        self.add('不要主动提父亲病情')
        mcp = MCPServer(self.service, scope='dm', author='alice')
        self.assertIn('青鸟', str(mcp.call_tool('memory.recall', {'query': '精确青鸟'})))
        self.assertNotIn('海鸥', str(mcp.call_tool('memory.recall', {'query': '父亲病情'})))

    def test_close_releases_factory_owned_backend_exactly_once(self):
        self.add('我喜欢青鸟')
        closed = []
        class Backend:
            def search(self, query, *, limit=10):
                return []
            def close(self):
                closed.append(True)
        backend = Backend()
        with self.service.store.engine() as engine:
            adapter = AdaptiveMemoryAdapter(engine, backend_factory=lambda docs: {'graph': backend, 'iterative': backend})
            adapter.bind_context(owner=stable_id('dm', 'alice'), vetoes={}, proactive=True, now=self.now)
            adapter.search('青鸟关系', {'requester': stable_id('dm', 'alice')})
            adapter.close()
            adapter.close()
        self.assertEqual(closed, [True])

    def test_host_filter_is_preserved_and_its_exception_fails_closed(self):
        self.add('我喜欢青鸟')
        observed = []
        def deny(evidence):
            observed.append(evidence)
            return None
        template = AdaptiveRetrievalController({'local': FunctionBackend(lambda *a, **k: [])},
                                               evidence_filter=deny)
        with self.service.store.engine() as engine:
            adapter = AdaptiveMemoryAdapter(engine, controller=template)
            adapter.bind_context(owner=stable_id('dm', 'alice'), vetoes={}, proactive=True)
            self.assertEqual(adapter.search('精确青鸟', {'requester': stable_id('dm', 'alice')}), [])
            self.assertTrue(observed)
            self.assertIn('青鸟', observed[0].text)
            def broken(evidence):
                raise RuntimeError('policy unavailable')
            template.evidence_filter = broken
            self.assertEqual(adapter.search('精确青鸟', {'requester': stable_id('dm', 'alice')}), [])
            self.assertEqual(adapter.last_result['stop_reason'], 'policy-error')
            adapter.close()

    def test_verification_failure_never_retries_outside_the_shared_budget(self):
        self.add('我喜欢青鸟')
        calls = []
        class BadVerifier:
            def verify(self, query, evidence):
                calls.append(True)
                raise OSError('verifier unavailable')
        with self.service.store.engine() as engine:
            adapter = AdaptiveMemoryAdapter(engine, budget=RetrievalBudget(max_rounds=1),
                backend_factory=lambda documents: {'verifier': BadVerifier()})
            adapter.bind_context(owner=stable_id('dm', 'alice'), vetoes={}, proactive=True)
            adapter.search('精确青鸟', {'requester': stable_id('dm', 'alice')})
            self.assertEqual(calls, [True])
            self.assertEqual(adapter.last_result['rounds'], 1)
            self.assertEqual(len(adapter.last_result['trace']), 1)
            self.assertEqual(adapter.last_result['stop_reason'], 'verification-error')
            adapter.close()

    @unittest.skipUnless(importlib.util.find_spec('jieba'), 'optional hybrid dependency jieba')
    def test_existing_hybrid_configuration_still_runs_through_scope_hydration(self):
        seen = []
        class Embedding:
            dim = 2
            def embed(self, texts):
                return [[1., 0.] for _ in texts]
            def cache_identity(self):
                return {'provider': 'test', 'model': 'bounded', 'version': '1', 'dim': 2}
        class Reranker:
            backend = 'test-real-contract'
            def rerank(self, query, documents):
                seen.extend(documents)
                return [{'index': index, 'score': .95} for index in range(len(documents))]
        with patch('moyuan.adapters.embedding.SiliconFlowEmbedding', return_value=Embedding()), \
                patch('moyuan.adapters.rerank.SiliconFlowReranker', return_value=Reranker()):
            self.service = configured_service(self.path, {'rag': {'mode': 'hybrid',
                'dim': 2, 'rerank_min_relevance': .5}}, lambda _: 'test-key')
            self.add('我喜欢青鸟')
            self.add('我喜欢保密海鸥', author='bob')
            context = self.service.context('dm', 'alice', '青鸟')
            self.assertGreater(context.count, 0)
            self.assertIn('青鸟', context.text)
            self.assertNotIn('海鸥', str(seen))
            self.assertEqual(self.service.status()['index_pending'], 0)
            self.service.adapter_factory = None
            self.service.forget('dm', 'alice')
            from moyuan.adapters.vector_store import SqliteVectorStore
            index = SqliteVectorStore(self.path.with_suffix('.index.db'))
            try:
                remaining = list(index.db.execute('SELECT text FROM chunks'))
                self.assertNotIn('青鸟', str(remaining))
                self.assertIn('海鸥', str(remaining))
                self.assertNotIn('青鸟', str(list(index.db.execute('SELECT tokens FROM keyword_chunks'))))
            finally:
                index.close()


if __name__ == '__main__':
    unittest.main()
