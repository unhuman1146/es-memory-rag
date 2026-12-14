"""Independent third-branch integration regressions; real Hybrid and ChatPath.

The engine is real temporary SQLite. Retrieval/learned-reranker interfaces are
deterministic stubs: this tests plumbing and safety gates, not model quality.
Run after dot-sourcing E:\\MoyuanLab\\env.ps1; no production index or full suite.
"""
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from memory_engine import MemoryEngine, load_config
from adapters.hybrid import HybridRAGAdapter
from adapters.chat_path import ChatPath, TurnBudget
from adapters.context_pager import ContextPager
from adapters.metadata_retrieval import RecallHints

NOW = 1_700_000_000.0
REQUESTER = 'audit:user'
IDENTITY = {'provider': 'integration-test', 'model': 'controlled', 'version': '1', 'dim': 2}
HINTS = RecallHints(persons=('person:a',), themes=('travel',))


class Embedding:
    dim = 2
    def cache_identity(self): return dict(IDENTITY)
    def embed(self, texts): return [[1., 0.] for _ in texts]


class Store:
    def __init__(self): self.base = []; self.calls = []
    def search(self, vector, limit=10, acl_filter=None):
        self.calls.append(('dense', limit))
        return [dict(c) for c in (self.base[:limit] if limit else self.base)]
    def keyword_search(self, query, limit=10, acl_filter=None):
        self.calls.append(('keyword', limit))
        return [dict(c, relevance=0., bm25_score=1.) for c in (self.base[:limit] if limit else self.base)]


class Directory:
    def __init__(self): self.rows = []; self.calls = []; self.hook = None
    def search(self, hints, limit=45, acl_filter=None):
        self.calls.append((hints, limit, acl_filter))
        if self.hook: self.hook()
        return [dict(c, relevance=0., metadata_match=True) for c in self.rows[:limit]]


class Reranker:
    backend = 'controlled-test-double'
    def __init__(self): self.calls = []; self.scores = {}; self.hook = None
    def rerank(self, query, documents):
        ids = [re.search(r'ID=([A-Za-z0-9_]+)', d).group(1) for d in documents]
        self.calls.append((ids, list(documents)))
        if self.hook: self.hook()
        return [{'index': i, 'score': self.scores.get(mid, .8)} for i, mid in enumerate(ids)
                if self.scores.get(mid, .8) is not None]


class MetadataIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='metadata-integration-')
        self.engine = MemoryEngine(Path(self.tmp.name) / 'authority.db', load_config())
        self.store, self.directory, self.reranker = Store(), Directory(), Reranker()
        self.adapter = HybridRAGAdapter(Embedding(), self.store, engine=self.engine,
            reranker=self.reranker, min_relevance=.51, rerank_min_relevance=.5,
            metadata_retrieval=self.directory, metadata_limit=45)
        self.batch = 0

    def tearDown(self):
        self.engine.close()
        self.tmp.cleanup()

    def seed(self, base=(), metadata=(), long_object=0):
        self.batch += 1
        event_id = 'seed-' + str(self.batch)
        ids = list(dict.fromkeys(list(base) + list(metadata)))
        actions = []
        for mid in ids:
            actions.append({'kind': 'add', 'id': mid, 'weight': 50, 'body': 'raw-' + mid,
                'facts': [{'subject': REQUESTER, 'predicate': '记录', 'object': 'ID=' + mid + ' ' + '长' * long_object,
                           'time': '2026-11-04', 'negated': False, 'source_ids': [event_id], 'core': True}]})
        self.engine.process_event({'id': event_id, 'kind': 'human_message', 'sender_id': REQUESTER,
            'peer_id': 'audit-peer', 'visibility': 'shared', 'content': event_id, 'actions': actions}, NOW)
        records = {}
        for index, mid in enumerate(ids):
            row = self.engine.row(mid)
            records[mid] = {'memory_id': mid, 'revision': row['revision'], 'chunk_index': 0,
                'projection_hash': 'hash-' + mid, 'text': 'ID=' + mid,
                'relevance': 1.0 - index * .00001,
                'metadata': {'_embedding_identity': dict(IDENTITY), 'owner': REQUESTER,
                             'visibility': 'shared', 'weight': 50}}
        self.store.base.extend(records[mid] for mid in base)
        self.directory.rows.extend(records[mid] for mid in metadata)

    def path(self, **kwargs): return ChatPath(self.engine, self.adapter, clock=lambda: NOW, **kwargs)

    def ask(self, path=None, **kwargs):
        return (path or self.path()).inject([{'role': 'user', 'content': 'travel memory'}],
                                            requester=REQUESTER, **kwargs)

    @staticmethod
    def ids(report): return [r['memory_id'] for r in report['injected']]

    def test_base_candidates_survive_addition_before_real_rerank(self):
        base = ['b%03d' % i for i in range(45)]
        extra = ['m%03d' % i for i in range(45)]
        self.seed(base, extra)
        normal = self.adapter.search('travel', {'requester': REQUESTER}, limit=45)
        hinted = self.adapter.search_with_hints('travel', HINTS, {'requester': REQUESTER}, limit=45)
        self.assertEqual([c['memory_id'] for c in hinted[:45]], [c['memory_id'] for c in normal])
        self.assertEqual(len(hinted), 90)
        report = self.ask(recall_hints=HINTS)
        sent = self.reranker.calls[-1][0]
        self.assertTrue(set(base).issubset(sent))
        self.assertTrue(set(extra).issubset(sent))
        self.assertEqual(report['rerank']['status'], 'ok')
        self.assertLessEqual(len(self.ids(report)), 15)

    def test_overlap_is_deduplicated_but_matching_text_from_both_is_preserved(self):
        self.seed(['both'], ['both'])
        self.directory.rows[0] = dict(self.directory.rows[0], text='ID=both metadata-matching-excerpt')
        report = self.ask(recall_hints=HINTS)
        self.assertEqual(self.ids(report), ['both'])
        ids, docs = self.reranker.calls[-1]
        self.assertEqual(ids, ['both'])
        self.assertIn('metadata-matching-excerpt', docs[0])

    def test_metadata_missing_or_partial_never_narrows_original_dual_results(self):
        self.seed(['b0', 'b1', 'b2'], ['m0'])
        base = self.adapter.search('travel', {'requester': REQUESTER}, limit=45)
        full_rows = self.directory.rows
        self.directory.rows = []
        empty = self.adapter.search_with_hints('travel', HINTS, {'requester': REQUESTER}, limit=45)
        self.assertEqual(empty, base)
        self.directory.rows = full_rows
        partial = self.adapter.search_with_hints('travel', HINTS, {'requester': REQUESTER}, limit=45)
        self.assertEqual([c['memory_id'] for c in partial], ['b0', 'b1', 'b2', 'm0'])

    def test_metadata_low_and_unscored_items_cannot_cross_rerank_threshold(self):
        self.seed(['base'], ['low', 'unscored', 'pass'])
        self.reranker.scores.update(low=.499, unscored=None, **{'pass': .5})
        report = self.ask(recall_hints=HINTS)
        self.assertEqual(set(self.reranker.calls[-1][0]), {'base', 'low', 'unscored', 'pass'})
        self.assertEqual(set(self.ids(report)), {'base', 'pass'})
        denied = {r['memory_id']: r['reason'] for r in report['omitted']}
        self.assertEqual(denied['low'], 'below_rerank_relevance_or_unscored')
        self.assertEqual(denied['unscored'], 'below_rerank_relevance_or_unscored')

    def test_authority_filters_stale_private_deleted_metadata_before_rerank(self):
        self.seed(['base'], ['private', 'stale', 'deleted', 'valid'])
        self.engine.db.execute("UPDATE memories SET visibility='private',owner='other' WHERE id='private'")
        self.engine.db.execute("UPDATE memories SET revision=revision+1 WHERE id='stale'")
        self.engine.db.execute("UPDATE memories SET deleted_at=? WHERE id='deleted'", (NOW,))
        self.engine.db.commit()
        report = self.ask(recall_hints=HINTS)
        self.assertEqual(set(self.reranker.calls[-1][0]), {'base', 'valid'})
        self.assertEqual(set(self.ids(report)), {'base', 'valid'})

    def test_directory_race_cannot_leak_previously_allowed_base(self):
        self.seed(['base'], ['meta'])
        def revoke():
            self.engine.db.execute("UPDATE memories SET visibility='private',owner='other' WHERE id='base'")
            self.engine.db.commit()
        self.directory.hook = revoke
        report = self.ask(recall_hints=HINTS)
        self.assertEqual(self.reranker.calls[-1][0], ['meta'])
        self.assertEqual(self.ids(report), ['meta'])
        self.assertNotIn('ID=base', report['block'])

    def test_post_rerank_race_drops_metadata_revision_change(self):
        self.seed(['base'], ['meta'])
        def change():
            self.engine.db.execute("UPDATE memories SET revision=revision+1 WHERE id='meta'")
            self.engine.db.commit()
        self.reranker.hook = change
        report = self.ask(recall_hints=HINTS)
        self.assertEqual(self.ids(report), ['base'])
        self.assertNotIn('ID=meta', report['block'])

    def test_true_reranker_still_required_with_metadata(self):
        self.seed(['base'], ['meta'])
        self.adapter.reranker = None
        report = self.ask(recall_hints=HINTS)
        self.assertEqual(self.ids(report), [])
        self.assertNotEqual(report['rerank']['status'], 'ok')

    def test_top15_and_six_thousand_token_budget_cover_union(self):
        self.seed(['b%02d' % i for i in range(18)], ['m%02d' % i for i in range(18)])
        report = self.ask(recall_hints=HINTS)
        self.assertEqual(len(self.reranker.calls[-1][0]), 36)
        self.assertEqual(len(self.ids(report)), 15)
        self.assertLessEqual(report['tokens'], 6000)
        self.assertEqual(report['budget']['limit'], 6000)

    def test_large_atoms_are_trimmed_at_six_thousand_tokens(self):
        self.seed(['b%02d' % i for i in range(10)], ['m%02d' % i for i in range(10)], long_object=1100)
        report = self.ask(recall_hints=HINTS)
        self.assertLessEqual(report['tokens'], 6000)
        self.assertLess(len(self.ids(report)), 15)
        self.assertGreater(report['stats']['dropped_by_budget'], 0)

    def test_recall_shares_budget_deduplicates_and_does_not_reuse_hints(self):
        self.seed(['b0', 'b1', 'b2', 'b3'], ['m0', 'm1', 'm2'])
        path, budget = self.path(top_k=2), TurnBudget(650)
        first = self.ask(path, turn_budget=budget, recall_hints=HINTS)
        second = path.recall('another trip', requester=REQUESTER, turn_budget=budget, recall_hints=HINTS)
        self.assertEqual(len(self.ids(first)), 2)
        self.assertEqual(len(self.ids(second)), 2)
        self.assertFalse(set(self.ids(first)) & set(self.ids(second)))
        self.assertEqual(budget.injected_ids, set(self.ids(first) + self.ids(second)))
        self.assertEqual(budget.remaining, 650 - first['tokens'] - second['tokens'])
        calls = len(self.directory.calls)
        self.ask(path)
        self.assertEqual(len(self.directory.calls), calls)

    def test_pager_forwards_explicit_hints_and_next_frame_does_not_reuse(self):
        self.seed(['base'], ['meta'])
        pager, path = ContextPager(acl=lambda row, who: True), self.path()
        frame = pager.prepare(system='', ledger='', current='travel', history=[], requester=REQUESTER,
                              scope='audit', path=path, recall_hints=HINTS)
        self.assertEqual(set(self.ids(frame.memory_report)), {'base', 'meta'})
        self.assertIs(self.directory.calls[-1][0], HINTS)
        calls = len(self.directory.calls)
        next_frame = pager.prepare(system='', ledger='', current='travel', history=[], requester=REQUESTER,
                                   scope='audit', path=path)
        self.assertEqual(self.ids(next_frame.memory_report), ['base'])
        self.assertEqual(len(self.directory.calls), calls)

    def test_metadata_must_not_short_circuit_dual_refill_after_turn_exclusions(self):
        base = ['b%03d' % i for i in range(90)]
        extra = ['m%03d' % i for i in range(45)]
        self.seed(base, extra)
        self.reranker.scores['b089'] = .99
        def budget():
            state = TurnBudget(6000)
            state.injected_ids.update(base[:40])
            return state
        without = self.ask(turn_budget=budget())
        base_sent = set(self.reranker.calls[-1][0])
        with_hints = self.ask(turn_budget=budget(), recall_hints=HINTS)
        hinted_sent = set(self.reranker.calls[-1][0])
        self.assertIn('b089', self.ids(without))
        self.assertTrue(base_sent.issubset(hinted_sent),
            'M stopped original B refill; lost before rerank: ' + repr(sorted(base_sent - hinted_sent)))
        self.assertIn('b089', self.ids(with_hints))

    def test_hint_queries_do_not_rewrite_authority(self):
        self.seed(['base'], ['meta'])
        before = [dict(self.engine.row(mid)) for mid in ('base', 'meta')]
        self.ask(recall_hints=HINTS)
        self.assertEqual([dict(self.engine.row(mid)) for mid in ('base', 'meta')], before)


if __name__ == '__main__':
    unittest.main(verbosity=2)
