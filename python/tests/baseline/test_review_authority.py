"""Offline regressions for authority checks at external and final boundaries."""
import importlib.util
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from memory_engine import MemoryEngine, load_config
from test_chat_path import event, fact, NOW
from test_hybrid import Embedding, Reranker
from adapters.chat_path import ChatPath, estimate_tokens
from adapters.hybrid import HybridRAGAdapter
from adapters.keyword_store import HybridSqliteStore, JiebaTokenizer
from adapters.sync import sync_once


@unittest.skipUnless(importlib.util.find_spec('jieba'), 'optional hybrid dependency')
class AuthorityBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = JiebaTokenizer(extra_words=['墨渊'])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.engine = MemoryEngine(self.root/'memory.db', load_config())
        self.store = HybridSqliteStore(self.root/'index.db', self.tokenizer)
        self.reranker = Reranker()
        self.adapter = HybridRAGAdapter(Embedding(), self.store, engine=self.engine,
                                       reranker=self.reranker, rerank_min_relevance=0.5)

    def tearDown(self):
        self.store.close()
        self.engine.close()
        self.tmp.cleanup()

    def put(self, mid):
        eid = 'boundary-'+mid
        self.engine.process_event(event(eid=eid,mid=mid,content=eid,
            facts=[fact(obj='墨渊秘密'+mid,eid=eid)]),NOW)
        self.assertEqual(sync_once(self.engine,self.adapter)['failed'],0)

    def mutate(self, sql):
        db = sqlite3.connect(self.root/'memory.db')
        try:
            with db:
                db.execute(sql)
        finally:
            db.close()

    def ask(self, path=None):
        return (path or ChatPath(self.engine,self.adapter)).inject(
            [{'content':'墨渊'}],requester='reader',user_initiated=True)

    def test_revocation_between_prefilter_candidates_never_reaches_reranker(self):
        self.put('a'); self.put('b')
        path = ChatPath(self.engine,self.adapter)
        original = path._authority_reason
        fired = []
        def check(cand, requester):
            if (not fired and cand['memory_id']=='b'
                    and sys._getframe(1).f_code.co_name=='inject'):
                fired.append(True)
                self.mutate("UPDATE memories SET visibility='private',owner='other' WHERE id='a'")
            return original(cand, requester)
        path._authority_reason = check
        report = self.ask(path)
        self.assertTrue(fired)
        self.assertFalse(any('墨渊秘密a' in doc for batch in self.reranker.seen for doc in batch))
        self.assertEqual([c['memory_id'] for c in report['injected']],['b'])

    def test_budget_callback_cannot_reintroduce_revoked_or_obsolete_rows(self):
        changes = {
            'acl':("visibility='private',owner='other'",'permission_denied'),
            'revision':('revision=revision+1','stale_revision'),
            'deleted':('deleted_at=1700000001','unavailable'),
            'purged':('purged=1','unavailable'),
            'archived':("profile='archived'",'unavailable'),
        }
        for mid,(change,reason) in changes.items():
            with self.subTest(change=mid):
                self.put(mid)
                outer = self
                class Budget:
                    def fit_memory(self, hits, budget):
                        outer.mutate("UPDATE memories SET %s WHERE id='%s'" % (change,mid))
                        return hits, sum(h['tokens'] for h in hits),0
                report = self.ask(ChatPath(self.engine,self.adapter,budget=Budget()))
                self.assertNotIn(mid,[c['memory_id'] for c in report['injected']])
                self.assertNotIn('墨渊秘密'+mid,report['block'])
                self.assertIn({'memory_id':mid,'reason':reason},report['omitted'])

    def test_render_callbacks_are_followed_by_a_fresh_final_check(self):
        self.put('a'); self.put('b')
        outer = self
        class RenderingPath(ChatPath):
            def render(self, injected, report=None):
                block = super().render(injected, report)
                if injected:
                    mid = injected[0]['memory_id']
                    outer.mutate("UPDATE memories SET deleted_at=1700000001 WHERE id='%s'" % mid)
                return block
        report = self.ask(RenderingPath(self.engine,self.adapter))
        self.assertEqual(report['injected'],[])
        self.assertEqual(report['block'],'')
        self.assertEqual({c['memory_id'] for c in report['omitted']},{'a','b'})
        self.assertEqual(report['tokens'],estimate_tokens(report['block']))

    def test_adapter_authority_is_inherited_when_path_argument_is_missing(self):
        self.put('a')
        path = ChatPath(None,self.adapter)
        self.assertIs(path.engine,self.engine)
        original = self.adapter.search
        def search(*args, **kwargs):
            rows = original(*args, **kwargs)
            self.mutate("UPDATE memories SET visibility='private',owner='other' WHERE id='a'")
            return rows
        self.adapter.search = search
        report = self.ask(path)
        self.assertEqual(report['injected'],[])
        self.assertEqual(self.reranker.seen,[])

    def test_hybrid_without_any_authority_is_rejected(self):
        self.adapter.engine = None
        with self.assertRaisesRegex(ValueError,'authoritative engine'):
            ChatPath(None,self.adapter)

    def test_final_snapshot_does_not_leave_a_transaction_open(self):
        self.put('a')
        before = dict(self.engine.row('a'))
        report = self.ask()
        self.assertEqual(report['stats']['injected'],1)
        self.assertFalse(self.engine.db.in_transaction)
        self.assertEqual(before,dict(self.engine.row('a')))


if __name__=='__main__':
    unittest.main(verbosity=2)
