"""Keyword rank-stream correctness and <=30K standalone microbenchmark.

Run after dot-sourcing E:\\MoyuanLab\\env.ps1. No real model or network calls.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import random
import statistics
import sys
import tempfile
import time
import unittest
from array import array
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adapters.keyword_store import HybridSqliteStore, JiebaTokenizer
from adapters.vector_store import SqliteVectorStore

VECTOR = [1.0] + [0.0] * 1023


def legacy_search(store, query, limit=10, acl_filter=None):
    """Frozen pre-optimization JOIN+bm25 ordering as an independent oracle."""
    store.sync_keywords()
    if store.pending_keywords():
        raise RuntimeError('fixture is not ready')
    tokens = list(dict.fromkeys(store.tokenizer.tokens(query)))[:64]
    if not tokens:
        return []
    expression = ' OR '.join('"' + t.replace('"', '""') + '"' for t in tokens)
    sql = '''SELECT c.memory_id,c.revision,c.chunk_index,c.text,c.metadata,c.projection_hash,
 bm25(keyword_chunks) FROM keyword_chunks JOIN chunks c
 ON keyword_chunks.memory_id=c.memory_id AND keyword_chunks.revision=c.revision
 AND keyword_chunks.chunk_index=c.chunk_index AND keyword_chunks.projection_hash=c.projection_hash
 WHERE keyword_chunks MATCH ?'''
    args = [expression]
    acl_filter = acl_filter or {}
    owner = acl_filter.get('owner') or acl_filter.get('requester')
    if owner:
        sql += " AND (json_extract(c.metadata,'$.owner') IS NULL OR json_extract(c.metadata,'$.owner')=? OR json_extract(c.metadata,'$.visibility')='shared')"
        args.append(owner)
    visibility = acl_filter.get('visibility')
    if visibility:
        sql += " AND (json_extract(c.metadata,'$.visibility') IS NULL OR json_extract(c.metadata,'$.visibility') IN (%s))" % ','.join('?' for _ in visibility)
        args.extend(visibility)
    sql += ' ORDER BY bm25(keyword_chunks),c.memory_id,c.chunk_index'
    result, seen = [], set()
    cursor = store.db.execute(sql, args)
    try:
        for r in cursor:
            if r[0] in seen:
                continue
            seen.add(r[0])
            result.append({'memory_id':r[0], 'revision':r[1], 'chunk_index':r[2],
                           'text':r[3], 'metadata':json.loads(r[4]), 'projection_hash':r[5],
                           'relevance':0.0, 'bm25_score':-r[6]})
            if limit and len(result) >= limit:
                break
    finally:
        cursor.close()
    return result


@unittest.skipUnless(importlib.util.find_spec('jieba'), 'optional hybrid dependency: jieba')
class KeywordRankTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = JiebaTokenizer()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='keyword-rank-')
        self.store = HybridSqliteStore(Path(self.tmp.name) / 'index.db', self.tokenizer)
        # Disposable correctness fixtures exercise transactions, not power-loss
        # durability; avoid a full external-drive fsync for every tiny fixture.
        self.store.db.execute('PRAGMA synchronous=NORMAL')

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def put(self, mid, texts, metadata=None):
        if isinstance(texts, str):
            texts = [texts]
        self.store.upsert(mid, 1, texts, [VECTOR] * len(texts), metadata or {}, 'hash-' + mid)

    def drain(self):
        while self.store.pending_keywords():
            self.store.sync_keywords()

    def test_rank_scores_and_topk_match_legacy_allowing_only_equal_score_ties(self):
        rng = random.Random(7192)
        for i in range(80):
            texts = [('杭州 ' * rng.randint(1, 8)) + ('海豚 ' * rng.randint(0, 5)) + ('资料 ' * rng.randint(0, 20))
                     for _ in range(rng.randint(1, 4))]
            self.put('m%03d' % i, texts, {'owner': 'a' if i % 2 else 'b', 'visibility': 'private' if i % 3 else 'shared'})
        self.drain()
        for query in ('杭州', '海豚', '杭州 海豚', '不存在', '!!! "'):
            for acl in ({}, {'requester': 'a'}, {'owner': 'b', 'visibility': ['shared']}):
                expected_all = legacy_search(self.store, query, 0, acl)
                expected_by_id = {r['memory_id']:r for r in expected_all}
                for limit in (1, 5, 45, 0):
                    actual = self.store.keyword_search(query, limit, acl)
                    expected = expected_all[:limit] if limit else expected_all
                    self.assertEqual(len(actual), len(expected))
                    self.assertEqual(len({r['memory_id'] for r in actual}), len(actual))
                    for got, ranked in zip(actual, expected):
                        self.assertAlmostEqual(got['bm25_score'], ranked['bm25_score'], places=14)
                        best = expected_by_id[got['memory_id']]
                        self.assertAlmostEqual(got['bm25_score'], best['bm25_score'], places=14)
                        self.assertEqual(got['revision'], best['revision'])

    def test_equal_scores_use_native_fts_order_not_lexical_memory_id(self):
        for mid in ('z', 'a', 'm'):
            self.put(mid, '杭州资料')
        self.drain()
        native = [r[0] for r in self.store.db.execute("SELECT memory_id FROM keyword_chunks WHERE keyword_chunks MATCH '杭州' AND rank MATCH 'bm25()' ORDER BY rank")]
        actual = [r['memory_id'] for r in self.store.keyword_search('杭州', 2)]
        self.assertEqual(actual, native[:2])
        # Installed SQLite's ties are rowid ordered; this explicitly records
        # the observable departure from the old lexical [a,m,z] order.
        self.assertEqual(native, ['z', 'a', 'm'])
        self.assertEqual([r['memory_id'] for r in legacy_search(self.store, '杭州', 2)], ['a', 'm'])

    def test_acl_rejections_continue_past_multiple_windows(self):
        for i in range(90):
            self.put('private%03d' % i, '杭州 杭州', {'owner':'other', 'visibility':'private'})
        self.put('allowed', '杭州 ' + '资料 ' * 20, {'owner':'owner', 'visibility':'shared'})
        self.drain()
        self.assertEqual([r['memory_id'] for r in self.store.keyword_search('杭州', 1, {'requester':'owner'})], ['allowed'])
        self.assertEqual([r['memory_id'] for r in self.store.keyword_search('杭州', 1, {'visibility':['shared']})], ['allowed'])

    def test_many_chunks_do_not_consume_distinct_memory_limit(self):
        self.put('many', ['杭州'] * 100)
        self.put('next', '杭州 资料')
        self.drain()
        hits = self.store.keyword_search('杭州', 2)
        self.assertEqual([r['memory_id'] for r in hits], ['many', 'next'])

    def test_stale_revision_hash_and_orphans_are_skipped_without_hidden_cap(self):
        for i in range(90):
            self.put('bad%03d' % i, '杭州')
        self.put('good', '杭州 ' + '资料 ' * 20)
        self.drain()
        with self.store.db:
            self.store.db.execute("UPDATE keyword_chunks SET revision=99 WHERE memory_id LIKE 'bad0%' AND memory_id<'bad080'")
            self.store.db.execute("UPDATE keyword_chunks SET projection_hash='wrong' WHERE memory_id LIKE 'bad08%'")
            self.store.db.execute("INSERT INTO keyword_chunks(memory_id,revision,chunk_index,projection_hash,tokens) VALUES('orphan',1,0,'x','杭州')")
        self.assertEqual([r['memory_id'] for r in self.store.keyword_search('杭州', 1)], ['good'])

    def test_bm25_mapping_is_pinned_despite_persistent_custom_rank(self):
        self.put('one', '杭州 杭州'); self.put('two', '杭州 海豚')
        self.drain()
        with self.store.db:
            self.store.db.execute("INSERT INTO keyword_chunks(keyword_chunks,rank) VALUES('rank','bm25(0,0,0,0,10)')")
        expected = legacy_search(self.store, '杭州', 0)
        actual = self.store.keyword_search('杭州', 0)
        self.assertEqual([(r['memory_id'],r['bm25_score']) for r in actual], [(r['memory_id'],r['bm25_score']) for r in expected])

    def test_final_batch_hydration_keeps_same_read_snapshot(self):
        self.put('one', '杭州资料'); self.drain()
        raw = self.store.db
        base = SqliteVectorStore(self.store.path)
        fired = []
        class Proxy:
            def __getattr__(self, name): return getattr(raw, name)
            def execute(self, sql, args=()):
                if sql.startswith('SELECT k.rowid') and not fired:
                    fired.append(True)
                    base.upsert('one', 2, ['海豚资料'], [VECTOR], {}, 'newhash')
                return raw.execute(sql, args)
        self.store.db = Proxy()
        try:
            result = self.store.keyword_search('杭州')
        finally:
            self.store.db = raw
            base.close()
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]['revision'], 1)
        self.assertEqual(self.store.keyword_search('杭州'), [])
        self.assertEqual(self.store.keyword_search('海豚')[0]['revision'], 2)

    def test_read_savepoint_does_not_commit_callers_existing_transaction(self):
        self.put('one', '杭州'); self.drain()
        self.store.db.execute("INSERT INTO keyword_meta VALUES('caller_pending','x')")
        self.store.keyword_search('杭州')
        self.assertTrue(self.store.db.in_transaction)
        self.store.db.rollback()
        self.assertIsNone(self.store.db.execute("SELECT value FROM keyword_meta WHERE key='caller_pending'").fetchone())

    def test_rank_plan_avoids_outer_join_sort_and_hydrates_only_one_window(self):
        for i in range(100): self.put(str(i), '杭州')
        self.drain()
        plan = self.store.db.execute("EXPLAIN QUERY PLAN SELECT rowid,rank FROM keyword_chunks WHERE keyword_chunks MATCH ? AND rank MATCH 'bm25()' ORDER BY rank", ('杭州',)).fetchall()
        self.assertNotIn('USE TEMP B-TREE', str(plan))
        trace = []
        self.store.db.set_trace_callback(trace.append)
        try:
            self.assertEqual(len(self.store.keyword_search('杭州', 1)), 1)
        finally:
            self.store.db.set_trace_callback(None)
        hydrations = [q for q in trace if q.startswith('SELECT k.rowid')]
        self.assertEqual(len(hydrations), 1)
        self.assertEqual(hydrations[0].split('IN (',1)[1].split(')',1)[0].count(',') + 1, 32)


def benchmark(n=30000):
    if not 1 <= n <= 100000:
        raise ValueError('microbenchmark is limited to 100000 records')
    tokenizer = JiebaTokenizer()
    with tempfile.TemporaryDirectory(prefix='keyword-micro-') as td:
        store = HybridSqliteStore(Path(td) / 'index.db', tokenizer)
        blob = array('f', VECTOR).tobytes()
        for start in range(0, n, 1000):
            chunks, fts, mapping = [], [], []
            for i in range(start, min(start+1000,n)):
                mid = 'm%08d' % i
                text = '旅行 往事 周末 徒步 记录 entry%08d' % i
                phash = hashlib.sha256(text.encode()).hexdigest()
                chunks.append((mid,1,0,text,blob,1024,'{"visibility":"shared"}',phash,0))
                fts.append((i+1,mid,1,0,phash,' '.join(tokenizer.tokens(text))))
                mapping.append((i+1,mid,0))
            with store.db:
                store.db.executemany('INSERT INTO chunks VALUES(?,?,?,?,?,?,?,?,?)', chunks)
                store.db.executemany('INSERT INTO keyword_chunks(rowid,memory_id,revision,chunk_index,projection_hash,tokens) VALUES(?,?,?,?,?,?)', fts)
                store.db.executemany('INSERT INTO keyword_rowids VALUES(?,?,?)', mapping)
                store.db.execute('DELETE FROM keyword_dirty')
        counts = {table:store.db.execute('SELECT COUNT(*) FROM '+table).fetchone()[0]
                  for table in ('chunks','keyword_chunks','keyword_rowids')}
        outcome = {'n':n,'dim':1024,'counts':counts,'temp_directory':td,
                   'note':'standalone keyword path, synthetic text, real jieba+SQLite, warm same connection; no authority join or model quality claim',
                   'queries':{}}
        for query in ('旅行', 'entry%08d' % (n-1)):
            expected = legacy_search(store, query, 45)
            actual = store.keyword_search(query, 45)
            assert [(x['memory_id'],x['bm25_score']) for x in actual] == [(x['memory_id'],x['bm25_score']) for x in expected]
            timings={'legacy_s':[], 'optimized_s':[]}
            for i in range(7):
                calls=[('legacy_s',legacy_search),('optimized_s',lambda s,q,k:s.keyword_search(q,k))]
                if i%2: calls.reverse()
                for label, fn in calls:
                    begin=time.perf_counter(); hits=fn(store,query,45)
                    timings[label].append(time.perf_counter()-begin)
                    assert len(hits)==len(expected)
            outcome['queries'][query] = dict(timings, legacy_median_s=statistics.median(timings['legacy_s']),
                optimized_median_s=statistics.median(timings['optimized_s']),returned=len(actual),same_ids_and_scores=True)
        outcome['rank_plan']=[list(r) for r in store.db.execute("EXPLAIN QUERY PLAN SELECT rowid,rank FROM keyword_chunks WHERE keyword_chunks MATCH ? AND rank MATCH 'bm25()' ORDER BY rank", ('旅行',))]
        store.close()
        print(json.dumps(outcome,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    if '--benchmark' in sys.argv:
        parser=argparse.ArgumentParser(); parser.add_argument('--benchmark',type=int,default=30000)
        benchmark(parser.parse_args().benchmark)
    else:
        unittest.main(verbosity=2)
