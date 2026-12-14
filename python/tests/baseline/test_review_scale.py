"""Independent exact-oracle, bounded-memory and migration regressions; offline."""
import json
import importlib.util
import math
import random
import sqlite3
import sys
import tempfile
import tracemalloc
import unittest
from array import array
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adapters.vector_store import SqliteVectorStore
from adapters.keyword_store import HybridSqliteStore, JiebaTokenizer, KeywordIndexNotReady
from adapters.sync import sync_once
from memory_engine import MemoryEngine


def vec(x, y=1.0):
    return [float(x), float(y)] + [0.0] * 1022


class DenseScaleReview(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = SqliteVectorStore(Path(self.tmp.name) / 'vectors.db')

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def oracle(self, query, limit, distinct):
        # Independent full-sort reference using persisted float32 values.
        records = []
        for mid, chunk, blob in self.store.db.execute('SELECT memory_id,chunk_index,vector FROM chunks ORDER BY rowid'):
            values = array('f')
            values.frombytes(blob)
            dot = sum(a*b for a, b in zip(query, values))
            norm = math.sqrt(sum(a*a for a in query) * sum(b*b for b in values))
            records.append((mid, chunk, dot / norm if norm else 0.0))
        records.sort(key=lambda x: x[2], reverse=True)
        if distinct:
            seen = set()
            records = [r for r in records if not (r[0] in seen or seen.add(r[0]))]
        return records[:limit] if limit else records

    def test_random_multichunk_exact_topk_matches_independent_oracle(self):
        rng = random.Random(9701)
        for i in range(25):
            vectors = [vec(rng.randrange(-10, 11), rng.randrange(1, 5)) for _ in range(rng.randrange(1, 8))]
            self.store.upsert('m%02d' % i, 1, ['text'] * len(vectors), vectors)
        for query in (vec(1, 0), vec(-2, 3), vec(0, 0)):
            for distinct in (True, False):
                for limit in (1, 2, 7, 25, 100, 0):
                    actual = self.store.search(query, limit, {'_distinct_memories': distinct})
                    expected = self.oracle(query, limit, distinct)
                    self.assertEqual([(r['memory_id'], r['chunk_index']) for r in actual], [(r[0], r[1]) for r in expected])
                    for got, want in zip(actual, expected):
                        self.assertAlmostEqual(got['relevance'], want[2], places=14)

    def test_many_top_chunks_of_one_memory_do_not_hide_other_memories(self):
        self.store.upsert('many', 1, ['x'] * 40, [vec(10)] * 40)
        self.store.upsert('other', 1, ['x'], [vec(1)])
        result = self.store.search(vec(1, 0), 2, {'_distinct_memories': True})
        self.assertEqual([(x['memory_id'], x['chunk_index']) for x in result], [('many', 0), ('other', 0)])

    def test_finite_topk_does_not_materialize_vector_corpus(self):
        for i in range(512):
            self.store.upsert(str(i), 1, ['text'], [vec(i)])
        tracemalloc.start()
        try:
            result = self.store.search(vec(1, 0), 5, {'_distinct_memories': True})
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertEqual(len(result), 5)
        # Corpus BLOBs alone exceed 2 MiB; finite top-k must stay well below it.
        self.assertLess(peak, 1024 * 1024, peak)

    def test_improving_chunks_do_not_accumulate_stale_heap_entries(self):
        self.store.upsert('improving', 1, ['text'] * 512, [vec(i) for i in range(512)])
        tracemalloc.start()
        try:
            result = self.store.search(vec(1, 0), 1, {'_distinct_memories': True})
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertEqual(result[0]['chunk_index'], 511)
        self.assertLess(peak, 1024 * 1024, peak)

    def test_low_rank_identity_and_dimension_errors_are_not_skipped(self):
        identity = dict(provider='audit', model='control', version='1', dim=1024)
        self.store.upsert('good', 1, ['x'], [vec(1, 0)], {'_embedding_identity': identity})
        self.store.upsert('wrong', 1, ['x'], [vec(-1, 0)])
        with self.assertRaisesRegex(ValueError, 'identity mismatch'):
            self.store.search(vec(1, 0), 1, {'_embedding_identity': identity})
        self.store.upsert('wrong', 1, ['x'], [[-1.0, 0.0]])
        with self.assertRaisesRegex(ValueError, 'dimension mismatch'):
            self.store.search(vec(1, 0), 1)


@unittest.skipUnless(importlib.util.find_spec('jieba'), 'optional hybrid dependency')
class KeywordScaleReview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = JiebaTokenizer()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def legacy(self, name='legacy.db', duplicate=False, tokenizer_identity=None):
        path = self.root / name
        store = SqliteVectorStore(path)
        store.upsert('old', 1, ['杭州资料'], [vec(1)], {}, 'hash')
        store.db.executescript('''
CREATE TABLE keyword_meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);
CREATE TABLE keyword_dirty(job_id INTEGER PRIMARY KEY AUTOINCREMENT,memory_id TEXT NOT NULL UNIQUE);
CREATE VIRTUAL TABLE keyword_chunks USING fts5(memory_id UNINDEXED,revision UNINDEXED,
chunk_index UNINDEXED,projection_hash UNINDEXED,tokens,tokenize='unicode61 remove_diacritics 0');
CREATE TRIGGER keyword_delete AFTER DELETE ON chunks BEGIN
 DELETE FROM keyword_chunks WHERE memory_id=old.memory_id AND chunk_index=old.chunk_index;
 INSERT OR REPLACE INTO keyword_dirty(memory_id) VALUES(old.memory_id);
END;
''')
        store.db.execute('INSERT INTO keyword_meta VALUES(?,?)', ('tokenizer', tokenizer_identity or self.tokenizer.identity))
        tokens = ' '.join(self.tokenizer.tokens('杭州资料'))
        store.db.execute('INSERT INTO keyword_chunks(rowid,memory_id,revision,chunk_index,projection_hash,tokens) VALUES(41,?,?,?,?,?)', ('old', 1, 0, 'hash', tokens))
        if duplicate:
            store.db.execute('INSERT INTO keyword_chunks(rowid,memory_id,revision,chunk_index,projection_hash,tokens) VALUES(42,?,?,?,?,?)', ('old', 1, 0, 'hash', tokens))
        store.db.commit()
        store.close()
        return path

    def test_existing_fts_migrates_rowids_and_base_writer_deletes_atomically(self):
        path = self.legacy()
        store = HybridSqliteStore(path, self.tokenizer)
        base = SqliteVectorStore(path)
        try:
            self.assertEqual(store.db.execute('SELECT * FROM keyword_rowids').fetchall(), [(41, 'old', 0)])
            self.assertEqual(store.keyword_search('杭州')[0]['memory_id'], 'old')
            base.db.execute('DELETE FROM chunks WHERE memory_id=?', ('old',))
            base.db.rollback()
            self.assertEqual(store.db.execute('SELECT COUNT(*) FROM keyword_rowids').fetchone()[0], 1)
            self.assertEqual(len(store.keyword_search('杭州')), 1)
            base.upsert('old', 2, ['海豚资料'], [vec(2)], {}, 'newhash')
            self.assertEqual(store.db.execute('SELECT COUNT(*) FROM keyword_chunks').fetchone()[0], 0)
            self.assertEqual(store.db.execute('SELECT COUNT(*) FROM keyword_rowids').fetchone()[0], 0)
            self.assertEqual(len(store.keyword_search('海豚')), 1)
            base.delete('old')
            self.assertEqual(store.db.execute('SELECT COUNT(*) FROM keyword_chunks').fetchone()[0], 0)
            self.assertEqual(store.db.execute('SELECT COUNT(*) FROM keyword_rowids').fetchone()[0], 0)
        finally:
            base.close()
            store.close()
        store = HybridSqliteStore(path, self.tokenizer)
        try:
            self.assertEqual(store.keyword_search('海豚'), [])
        finally:
            store.close()

    def test_failed_migration_rolls_back_schema_and_trigger_changes(self):
        for duplicate, identity, error in ((True, None, sqlite3.IntegrityError), (False, 'wrong-tokenizer', KeywordIndexNotReady)):
            path = self.legacy('bad-%s.db' % duplicate, duplicate, identity)
            with self.assertRaises(error):
                HybridSqliteStore(path, self.tokenizer)
            db = sqlite3.connect(path)
            try:
                self.assertIsNone(db.execute("SELECT name FROM sqlite_master WHERE name='keyword_rowids'").fetchone())
                self.assertIsNone(db.execute("SELECT value FROM keyword_meta WHERE key='rowid_schema'").fetchone())
                trigger = db.execute("SELECT sql FROM sqlite_master WHERE name='keyword_delete'").fetchone()[0]
                self.assertNotIn('keyword_rowids', trigger)
            finally:
                db.close()

    def test_base_sql_update_tracks_changed_memory_and_chunk_identity(self):
        path = self.root / 'update.db'
        store = HybridSqliteStore(path, self.tokenizer)
        base = SqliteVectorStore(path)
        try:
            base.upsert('old', 1, ['杭州资料', '海豚资料'], [vec(1), vec(2)], {}, 'hash')
            store.sync_keywords()
            with base.db:
                base.db.execute("UPDATE chunks SET memory_id='new',chunk_index=7,text='山川资料',revision=2,projection_hash='newhash' WHERE memory_id='old' AND chunk_index=0")
            self.assertEqual(store.db.execute("SELECT COUNT(*) FROM keyword_rowids WHERE memory_id='old'").fetchone()[0], 1)
            while store.pending_keywords():
                store.sync_keywords()
            self.assertEqual(store.keyword_search('杭州'), [])
            self.assertEqual([(r['memory_id'], r['chunk_index']) for r in store.keyword_search('山川')], [('new', 7)])
            self.assertEqual([r['memory_id'] for r in store.keyword_search('海豚')], ['old'])
        finally:
            base.close()
            store.close()

    def test_failed_fts_insert_rolls_back_mapping_and_keeps_dirty_job(self):
        store = HybridSqliteStore(self.root / 'fail.db', self.tokenizer)
        try:
            store.upsert('one', 1, ['杭州资料'], [vec(1)], {}, 'hash')
            def authorize(action, name, *_):
                return sqlite3.SQLITE_DENY if action == sqlite3.SQLITE_INSERT and name == 'keyword_chunks' else sqlite3.SQLITE_OK
            store.db.set_authorizer(authorize)
            with self.assertRaises(sqlite3.DatabaseError):
                store.sync_keywords()
            store.db.set_authorizer(None)
            self.assertEqual(store.pending_keywords(), 1)
            self.assertEqual(store.db.execute('SELECT COUNT(*) FROM keyword_rowids').fetchone()[0], 0)
            self.assertEqual(store.db.execute('SELECT COUNT(*) FROM keyword_chunks').fetchone()[0], 0)
            self.assertEqual(store.sync_keywords()['pending'], 0)
            self.assertEqual(len(store.keyword_search('杭州')), 1)
        finally:
            store.close()

    def test_backfill_work_does_not_grow_quadratically(self):
        results = []
        for n in (64, 256):
            store = HybridSqliteStore(self.root / ('steps%s.db' % n), self.tokenizer)
            try:
                for i in range(n):
                    store.upsert('m%s' % i, 1, ['杭州中文资料 %s' % i], [vec(1)], {}, 'hash')
                steps = [0]
                def progress():
                    steps[0] += 1
                    return 0
                store.db.set_progress_handler(progress, 1)
                while store.pending_keywords():
                    store.sync_keywords()
                store.db.set_progress_handler(None, 0)
                results.append(steps[0])
                self.assertEqual(store.db.execute('SELECT COUNT(*) FROM keyword_rowids').fetchone()[0], n)
            finally:
                store.close()
        self.assertLess(results[1], results[0] * 6, results)


class OutboxScaleReview(unittest.TestCase):
    def test_legacy_host_outbox_signature_remains_supported(self):
        with tempfile.TemporaryDirectory() as td:
            engine = MemoryEngine(Path(td) / 'authority.db')
            try:
                with engine.db:
                    engine.db.executemany('INSERT INTO outbox(memory_id,revision,operation,payload) VALUES(?,1,?,?)',
                        [('gone%s' % i, 'delete', '{}') for i in range(5)])
                class LegacyHost:
                    def outbox(self): return engine.outbox()
                    def __getattr__(self, name): return getattr(engine, name)
                class Adapter:
                    def delete(self, mid): return {'ok': True}
                report = sync_once(LegacyHost(), Adapter(), limit=2)
                self.assertEqual((report['processed'], report['acked']), (2, 2))
                self.assertEqual(len(engine.outbox()), 3)
            finally:
                engine.close()

    def test_internal_outbox_typeerror_is_not_swallowed_as_legacy(self):
        class BrokenHost:
            def outbox(self, limit=None): raise TypeError('implementation failure')
        with self.assertRaisesRegex(TypeError, 'implementation failure'):
            sync_once(BrokenHost(), object(), limit=2)

    def test_sync_reads_only_requested_pending_batch_and_uses_index(self):
        with tempfile.TemporaryDirectory() as td:
            engine = MemoryEngine(Path(td) / 'authority.db')
            try:
                with engine.db:
                    engine.db.executemany('INSERT INTO outbox(memory_id,revision,operation,payload) VALUES(?,1,?,?)',
                        [('gone%s' % i, 'delete', '{}') for i in range(25)])
                self.assertEqual(len(engine.outbox()), 25)
                self.assertEqual(len(engine.outbox(0)), 25)
                self.assertEqual(len(engine.outbox(3)), 3)
                queries = []
                engine.db.set_trace_callback(queries.append)
                class Adapter:
                    def delete(self, mid):
                        return {'ok': True}
                report = sync_once(engine, Adapter(), limit=3)
                engine.db.set_trace_callback(None)
                self.assertEqual((report['processed'], report['acked']), (3, 3))
                self.assertEqual(len(engine.outbox()), 22)
                select = [q for q in queries if q.startswith('SELECT * FROM outbox')]
                self.assertEqual(len(select), 1)
                self.assertTrue(select[0].endswith('LIMIT 3'), select)
                plan = engine.db.execute('EXPLAIN QUERY PLAN SELECT * FROM outbox WHERE ack=0 AND dead=0 ORDER BY id LIMIT 3').fetchall()
                self.assertIn('outbox_pending', ' '.join(str(tuple(r)) for r in plan))
            finally:
                engine.close()

    def test_legacy_outbox_adds_columns_before_pending_index(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'legacy.db'
            db = sqlite3.connect(path)
            db.execute('CREATE TABLE outbox(id INTEGER PRIMARY KEY AUTOINCREMENT,memory_id TEXT NOT NULL,revision INTEGER NOT NULL,operation TEXT NOT NULL,payload TEXT NOT NULL,ack INTEGER NOT NULL DEFAULT 0,UNIQUE(memory_id,revision))')
            db.commit()
            db.close()
            engine = MemoryEngine(path)
            try:
                self.assertEqual(engine.outbox(1), [])
                self.assertIsNotNone(engine.db.execute("SELECT name FROM sqlite_master WHERE name='outbox_pending'").fetchone())
            finally:
                engine.close()


if __name__ == '__main__':
    unittest.main(verbosity=2)
