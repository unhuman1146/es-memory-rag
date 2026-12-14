"""Small offline directory tests. No full suite or stress workload.

Run after dot-sourcing E:\\MoyuanLab\\env.ps1 so tempfile/SQLite cache stay on E:.
The tests deliberately use the legacy SqliteVectorStore writer as a separate
connection: no writer knows about this directory or executes Python callbacks.
"""
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adapters.metadata_retrieval import MetadataRetrieval, RecallHints
from adapters.vector_store import SqliteVectorStore
from adapters.embedding import HashingEmbedding
from adapters.rag_adapter import RAGAdapter

IDENTITY = {'provider': 'audit', 'model': 'test-vector', 'version': '1', 'dim': 2}


class MetadataRetrievalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='metadata-directory-')
        self.path = Path(self.tmp.name) / 'chunks.db'
        self.store = SqliteVectorStore(self.path)
        self.directory = MetadataRetrieval(self.store.db)
        self.writer = SqliteVectorStore(self.path)

    def tearDown(self):
        self.writer.close()
        self.store.close()
        self.tmp.cleanup()

    def put(self, memory_id, *, persons=('person:a',), themes=('travel',), when=100,
            weight=10, revision=1, visibility='shared', owner='owner:a', chunks=1, extra=None):
        meta = {'recall_persons': list(persons), 'recall_themes': list(themes), 'event_time': when,
                'weight': weight, 'visibility': visibility, 'owner': owner, '_embedding_identity': IDENTITY}
        if extra:
            meta.update(extra)
        self.writer.upsert(memory_id, revision, ['body ' + memory_id + ' chunk ' + str(i) for i in range(chunks)],
                           [[1., 0.]] * chunks, metadata=meta, projection_hash='hash-' + memory_id + '-' + str(revision))

    def ids(self, hints=None, **kwargs):
        return [r['memory_id'] for r in self.directory.search(hints or RecallHints(persons=('person:a',)), **kwargs)]

    def test_no_hints_disables_and_never_guesses_from_body(self):
        self.put('a', persons=(), themes=(), when=None, weight=None)
        self.directory.sync_pending()
        self.assertEqual(self.ids(RecallHints()), [])
        self.assertEqual(self.ids(RecallHints(persons=('body',))), [])
        with self.assertRaises(ValueError): self.directory.search('guess who was traveling')

    def test_many_to_many_or_within_and_between_dimensions(self):
        self.put('a', persons=('person:a', 'person:b'), themes=('travel', 'work'))
        self.put('b', persons=('person:b',), themes=('work',))
        self.put('c', persons=('person:c',), themes=('travel',))
        self.directory.sync_pending()
        hints = RecallHints(persons=('person:a', 'person:b'), themes=('travel',))
        self.assertEqual(self.ids(hints), ['a'])
        self.assertEqual(self.ids(RecallHints(themes=('travel', 'work'))), ['a', 'b', 'c'])
        plan = self.store.db.execute('EXPLAIN QUERY PLAN SELECT memory_id FROM recall_persons WHERE person=?', ('person:b',)).fetchall()
        self.assertTrue(any('INDEX' in str(row) and 'person=?' in str(row) for row in plan), plan)

    def test_time_is_event_time_inclusive_and_unknown_not_zero(self):
        self.put('a', when=0)
        self.put('b', when=10)
        self.put('unknown', when=None)
        self.directory.sync_pending()
        self.assertEqual(self.ids(RecallHints(event_time_from=0, event_time_to=10)), ['b', 'a'])
        self.assertEqual(self.ids(RecallHints(event_time_to=0)), ['a'])
        self.assertEqual(self.ids(), ['b', 'a', 'unknown'])

    def test_no_implicit_weight_floor_and_explicit_bounds_and_order(self):
        self.put('low', when=20, weight=0)
        self.put('high', when=10, weight=99)
        self.put('unknown', when=30, weight=None)
        self.directory.sync_pending()
        self.assertEqual(self.ids(), ['unknown', 'low', 'high'])
        self.assertEqual(self.ids(order_by='weight'), ['high', 'low', 'unknown'])
        self.assertEqual(self.ids(RecallHints(weight_min=0, weight_max=0)), ['low'])
        self.assertEqual(self.ids(RecallHints(weight_min=50)), ['high'])

    def test_legacy_update_invalidates_immediately_and_durable_queue_survives_reopen(self):
        self.put('a')
        self.directory.sync_pending()
        self.assertEqual(self.ids(), ['a'])
        self.put('a', revision=2, persons=('person:b',))
        self.assertEqual(self.ids(), [])
        self.assertEqual(self.directory.pending(), 1)
        self.store.close()
        self.store = SqliteVectorStore(self.path)
        self.directory = MetadataRetrieval(self.store.db)
        self.assertEqual(self.directory.pending(), 1)
        self.directory.sync_pending()
        self.assertEqual(self.ids(), [])
        result = self.directory.search(RecallHints(persons=('person:b',)))[0]
        self.assertEqual((result['revision'], result['projection_hash']), (2, 'hash-a-2'))
        self.assertEqual(result['metadata']['_embedding_identity'], IDENTITY)
        self.assertEqual(result['relevance'], 0)
        self.assertNotIn('rerank_score', result)
        self.assertNotIn('vector', result)

    def test_metadata_only_legacy_update_and_delete_invalidate_without_revision_change(self):
        self.put('a')
        self.directory.sync_pending()
        raw = json.loads(self.writer.db.execute('SELECT metadata FROM chunks').fetchone()[0])
        raw['recall_persons'] = ['person:b']
        self.writer.db.execute('UPDATE chunks SET metadata=?', (json.dumps(raw),))
        self.writer.db.commit()
        self.assertEqual(self.ids(), [])
        self.directory.sync_pending()
        self.assertEqual(self.ids(RecallHints(persons=('person:b',))), ['a'])
        self.writer.delete('a')
        self.assertEqual(self.ids(RecallHints(persons=('person:b',))), [])
        self.assertEqual(self.directory.sync_pending()['pending'], 0)

    def test_stale_generation_cannot_acknowledge_new_projection(self):
        self.put('a')
        old = self.store.db.execute('SELECT job_id,memory_id FROM recall_dirty').fetchone()
        self.put('a', revision=2)
        self.assertEqual(self.directory._sync_job(*old), (False, 0))
        self.assertEqual(self.directory.pending(), 1)
        self.directory.sync_pending()
        self.assertEqual(self.directory.search(RecallHints(persons=('person:a',)))[0]['revision'], 2)

    def test_current_chunk_revision_and_hash_are_joined_even_with_corrupt_directory(self):
        self.put('a')
        self.directory.sync_pending()
        self.store.db.execute("UPDATE recall_catalog SET revision=42")
        self.store.db.commit()
        self.assertEqual(self.ids(), [])
        self.store.db.execute("UPDATE recall_catalog SET revision=1,projection_hash='not-current'")
        self.store.db.commit()
        self.assertEqual(self.ids(), [])

    def test_partial_sync_missing_and_invalid_metadata_do_not_block_ready_candidates(self):
        self.put('a')
        self.put('b', extra={'event_time': 'yesterday'})
        self.put('c', extra={'recall_persons': 'person:a'})
        self.put('d', extra={'_embedding_identity': None})
        result = self.directory.sync_pending(limit=1)
        self.assertEqual(result['pending'], 3)
        self.assertEqual(self.ids(), ['a'])
        result = self.directory.sync_pending()
        self.assertEqual(result, {'processed': 3, 'rejected_chunks': 3, 'pending': 0})
        self.assertEqual(self.ids(), ['a'])
        self.assertEqual(self.store.total(), 4)

    def test_distinct_memory_limit_bounds_body_fetches_and_never_reads_vectors(self):
        self.put('a', when=30, chunks=8)
        self.put('b', when=20)
        self.put('c', when=10)
        self.directory.sync_pending()
        reads, statements = [], []
        def authorizer(action, table, column, database, source):
            if action == sqlite3.SQLITE_READ and table == 'chunks':
                reads.append(column)
                if column == 'vector': return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK
        self.store.db.set_authorizer(authorizer)
        self.store.db.set_trace_callback(statements.append)
        try:
            self.assertEqual(self.ids(limit=2), ['a', 'b'])
        finally:
            self.store.db.set_authorizer(None)
            self.store.db.set_trace_callback(None)
        bodies = [sql for sql in statements if sql.startswith('SELECT c.memory_id,c.revision,c.chunk_index,c.text')]
        self.assertEqual(len(bodies), 2)
        self.assertNotIn('vector', reads)

    def test_acl_is_prefiltered_before_limit_without_granting_authority(self):
        self.put('private', visibility='private', owner='owner:b', when=100)
        self.put('shared', when=1)
        self.directory.sync_pending()
        self.assertEqual(self.ids(limit=1), ['shared'])
        self.assertEqual(self.ids(limit=1, acl_filter={'requester': 'owner:a'}), ['shared'])
        self.assertEqual(self.ids(limit=1, acl_filter={'requester': 'owner:b'}), ['private'])
        self.assertEqual(self.ids(acl_filter={'visibility': []}), [])

    def test_rebuild_and_sync_never_modify_chunks(self):
        self.put('a')
        before = self.store.db.execute('SELECT * FROM chunks').fetchall()
        self.directory.sync_pending()
        self.assertEqual(self.directory.rebuild(), 1)
        self.assertEqual(self.ids(), [])
        self.directory.sync_pending()
        self.assertEqual(self.ids(), ['a'])
        self.assertEqual(self.store.db.execute('SELECT * FROM chunks').fetchall(), before)

    def test_worker_failure_rolls_back_and_leaves_durable_retry(self):
        self.put('a', chunks=2)
        original = self.directory._projection
        calls = []
        def broken(raw):
            calls.append(raw)
            if len(calls) == 2:
                raise RuntimeError('worker interrupted')
            return original(raw)
        self.directory._projection = broken
        with self.assertRaisesRegex(RuntimeError, 'worker interrupted'):
            self.directory.sync_pending()
        self.assertEqual(self.directory.pending(), 1)
        self.assertEqual(self.store.db.execute('SELECT COUNT(*) FROM recall_catalog').fetchone()[0], 0)
        self.assertEqual(self.store.db.execute('SELECT COUNT(*) FROM recall_persons').fetchone()[0], 0)
        self.directory._projection = original
        self.assertEqual(self.directory.sync_pending()['pending'], 0)
        self.assertEqual(self.ids(), ['a'])

    def test_bootstrap_existing_store_and_preserve_search_transaction(self):
        self.put('a')
        self.directory.sync_pending()
        self.store.db.execute('BEGIN')
        self.assertEqual(self.ids(), ['a'])
        self.assertTrue(self.store.db.in_transaction)
        with self.assertRaises(ValueError): self.directory.sync_pending()
        with self.assertRaises(ValueError): self.directory.rebuild()
        with self.assertRaises(ValueError): MetadataRetrieval(self.store.db)
        self.store.db.rollback()
        with SqliteVectorStoreContext(Path(self.tmp.name) / 'preexisting.db') as old:
            old.upsert('preexisting', 1, ['raw'], [[1, 0]],
                       {'recall_persons': ['person:a'], 'visibility': 'shared', '_embedding_identity': IDENTITY}, 'digest')
            directory = MetadataRetrieval(old.db)
            self.assertEqual(directory.pending(), 1)
            directory.sync_pending()
            self.assertEqual(directory.search(RecallHints(persons=('person:a',)))[0]['memory_id'], 'preexisting')

    def test_validation_exact_ids_sql_literals_and_bounded_limits(self):
        for kwargs in ({'persons': 'person:a'}, {'persons': ('',)}, {'themes': ['x'] * 65},
                       {'event_time_from': 'today'}, {'weight_min': True}, {'weight_min': -1},
                       {'event_time_from': float('nan')}, {'event_time_from': 2, 'event_time_to': 1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError): RecallHints(**kwargs)
        unusual = "person:' OR 1=1 --"
        self.put('a', persons=(unusual,))
        self.put('b')
        self.directory.sync_pending()
        self.assertEqual(self.ids(RecallHints(persons=(unusual,))), ['a'])
        self.assertEqual(self.ids(limit=0), [])
        for limit in (-1, True, 4097):
            with self.assertRaises(ValueError): self.directory.search(RecallHints(persons=('person:a',)), limit=limit)

    def test_rag_candidate_contract_does_not_claim_relevance(self):
        embedding = HashingEmbedding(dim=2)
        adapter = RAGAdapter(embedding, self.store, min_relevance=.5)
        self.put('a', extra={'_embedding_identity': adapter.embedding_identity})
        self.directory.sync_pending()
        raw = self.directory.search(RecallHints(persons=('person:a',)))
        self.assertEqual(adapter._search_candidates(raw, 'owner:a'), [])
        checked = adapter._search_candidates(raw, 'owner:a', apply_relevance_floor=False)
        self.assertEqual([r['memory_id'] for r in checked], ['a'])
        self.assertNotIn('rerank_score', checked[0])
        self.assertEqual(checked[0]['relevance'], 0)


class SqliteVectorStoreContext(SqliteVectorStore):
    def __enter__(self): return self
    def __exit__(self, *args): self.close()


if __name__ == '__main__':
    unittest.main(verbosity=2)
