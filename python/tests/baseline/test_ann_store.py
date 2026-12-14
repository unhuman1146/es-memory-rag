"""Small offline ANN integrity regressions; ANN recall is not exactness proof."""
import importlib.util
import json
import os
import tempfile
import unittest
from array import array
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adapters.ann_store import AnnHybridSqliteStore, AnnIndexNotReady
from adapters.vector_store import SqliteVectorStore

NATIVE = importlib.util.find_spec('usearch') is not None and importlib.util.find_spec('numpy') is not None
IDENTITY = {'provider':'ann-test','model':'two-dimensional','version':'1','dim':2}
META = {'_embedding_identity':IDENTITY,'visibility':'shared','owner':'reader'}
ACL = {'_embedding_identity':IDENTITY,'requester':'reader','owner':'reader','_distinct_memories':True}


class Tokenizer:
    identity = 'ann-tests-tokenizer-v1'
    def tokens(self, text):
        return str(text).lower().split()


@unittest.skipUnless(NATIVE, 'optional usearch/numpy dependencies')
class AnnIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='ann-tests-')
        self.root = Path(self.tmp.name)
        self.store = AnnHybridSqliteStore(self.root/'vectors.db',self.root/'snapshots',Tokenizer(),max_delta=32)

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def add(self, mid, vectors, meta=None):
        self.store.upsert(mid,1,[mid]*len(vectors),vectors,META if meta is None else meta,mid)

    def build(self, **kwargs):
        return self.store.build_ann(IDENTITY,threads=1,**kwargs)

    def search(self, query=(1.,0.), limit=2):
        return self.store.search(query,limit,ACL)

    def reopen(self, **kwargs):
        self.store.close()
        self.store = AnnHybridSqliteStore(self.root/'vectors.db',self.root/'snapshots',Tokenizer(),**kwargs)

    def test_default_policy_is_native_exact_and_512_mib_residency(self):
        self.assertIs(self.store.approximate,False)
        self.assertEqual(self.store.resident_max_bytes,512*1024*1024)
        self.add('one',[[1.,0.]])
        self.build()
        self.assertTrue(self.store.resident)

    def test_default_exhaustive_build_rejects_quantization(self):
        self.add('one',[[1.,0.]])
        for dtype in ('f16','i8'):
            with self.subTest(dtype=dtype),self.assertRaises(ValueError):
                self.build(dtype=dtype)

    def test_exhaustive_reader_rejects_experimental_quantized_snapshot(self):
        self.add('one',[[1.,0.]])
        self.store.approximate=True
        self.build(dtype='f16')
        self.assertEqual(self.search(limit=1)[0]['memory_id'],'one')
        self.reopen(approximate=False)
        with self.assertRaises(ValueError):self.search(limit=1)

    def test_exact_and_approximate_modes_reach_native_search_explicitly(self):
        for i,vector in enumerate([[1.,0.],[.8,.6],[0.,1.],[-1.,0.]]):
            self.add('m%d'%i,[vector])
        self.build(shard_size=2)
        expected = [r['memory_id'] for r in SqliteVectorStore.search(self.store,[1.,0.],2,ACL)]
        for approximate in (False,True):
            with self.subTest(approximate=approximate):
                self.reopen(approximate=approximate)
                self.store._load_manifest()
                calls = []
                class SearchSpy:
                    def __init__(self, native): self.native = native
                    def __len__(self): return len(self.native)
                    def search(self, *args, **kwargs):
                        calls.append(kwargs.get('exact'))
                        return self.native.search(*args,**kwargs)
                self.store._indexes = [SearchSpy(index) for index in self.store._indexes]
                self.assertEqual([r['memory_id'] for r in self.search()],expected)
                self.assertTrue(calls)
                self.assertEqual(set(calls),{not approximate})

    def test_zero_source_vectors_rank_above_negative_cosine_in_both_modes(self):
        for i in range(6): self.add('zero%d'%i,[[0.,0.]])
        for i in range(6): self.add('negative%d'%i,[[-1.,0.]])
        self.build()
        for approximate in (False,True):
            with self.subTest(approximate=approximate):
                self.reopen(approximate=approximate)
                result = self.search(limit=2)
                self.assertEqual(len(result),2)
                self.assertTrue(all(r['memory_id'].startswith('zero') for r in result))
                self.assertEqual([r['relevance'] for r in result],[0.,0.])
                zero_query = self.search((0.,0.),2)
                expected = SqliteVectorStore.search(self.store,[0.,0.],2,ACL)
                self.assertEqual([(r['memory_id'],r['relevance']) for r in zero_query],
                                 [(r['memory_id'],r['relevance']) for r in expected])

    def test_load_and_view_restore_requested_expansion_and_search_policy(self):
        from usearch.index import Index
        self.store.expansion_search = 17
        self.add('one',[[1.,0.]])
        self.add('two',[[0.,1.]])
        self.build()
        native_load, native_view = Index.load, Index.view
        for threshold,expected_resident,method in ((512*1024*1024,True,'load'),(0,False,'view')):
            with self.subTest(method=method):
                self.reopen(resident_max_bytes=threshold,expansion_search=73,approximate=True)
                calls = []
                def record_load(index, *args, **kwargs):
                    calls.append('load'); return native_load(index,*args,**kwargs)
                def record_view(index, *args, **kwargs):
                    calls.append('view'); return native_view(index,*args,**kwargs)
                with patch.object(Index,'load',record_load), patch.object(Index,'view',record_view):
                    self.assertEqual(self.search(limit=1)[0]['memory_id'],'one')
                self.assertIs(self.store.resident,expected_resident)
                self.assertEqual(calls,[method])
                self.assertIs(self.store.approximate,True)
                self.assertTrue(all(index.expansion_search==73 for index in self.store._indexes))

    def test_residency_threshold_uses_total_shard_bytes_and_inclusive_boundary(self):
        # Substitute file metadata only; native load/view still reads real tiny
        # snapshots, so testing a 512 MiB boundary allocates no large artifact.
        self.add('one',[[1.,0.]])
        self.add('two',[[0.,1.]])
        manifest = self.build(shard_size=1)
        self.assertEqual(len(manifest['shards']),2)
        final_name = Path(manifest['shards'][-1]['file']).name
        actual_stat = Path.stat
        for extra,expected in ((0,True),(1,False)):
            with self.subTest(total_bytes=512*1024*1024+extra):
                self.reopen()
                def simulated_size(path, *args, **kwargs):
                    result = actual_stat(path,*args,**kwargs)
                    if path.suffix=='.usearch':
                        fields = list(result)
                        fields[6] = 256*1024*1024 + (extra if path.name==final_name else 0)
                        return os.stat_result(fields)
                    return result
                with patch.object(Path,'stat',simulated_size):
                    self.assertEqual(self.search(limit=1)[0]['memory_id'],'one')
                    self.assertIs(self.store.resident,expected)

    def test_refill_after_private_shortlist(self):
        private = {**META,'owner':'other','visibility':'private'}
        for i in range(10): self.add('private%d'%i,[[1.,0.]],private)
        self.add('allowed1',[[.8,.6]])
        self.add('allowed2',[[.6,.8]])
        self.build()
        self.assertEqual([r['memory_id'] for r in self.search()],['allowed1','allowed2'])

    def test_refill_after_many_chunks_of_one_memory(self):
        self.add('many',[[1.,0.]]*12)
        self.add('other',[[.8,.6]])
        self.build(shard_size=5)
        self.assertEqual([r['memory_id'] for r in self.search()],['many','other'])

    def test_candidate_cap_is_explicit_not_false_exhaustion(self):
        self.store.max_candidates = 4
        self.add('many',[[1.,0.]]*12)
        self.add('other',[[.8,.6]])
        self.build()
        with self.assertRaisesRegex(AnnIndexNotReady,'candidate cap'):
            self.search()

    def test_base_writer_rowid_reuse_survives_restart(self):
        self.add('old',[[1.,0.]])
        self.build()
        old_rowid = self.store.db.execute('SELECT rowid FROM chunks').fetchone()[0]
        base = SqliteVectorStore(self.store.path)
        try:
            base.delete('old')
            base.upsert('new',2,['fresh'],[[0.,1.]],META,'new')
        finally:
            base.close()
        self.assertEqual(self.store.db.execute('SELECT rowid FROM chunks').fetchone()[0],old_rowid)
        self.store.close()
        self.store = AnnHybridSqliteStore(self.root/'vectors.db',self.root/'snapshots',Tokenizer())
        result = self.search((0.,1.),1)
        self.assertEqual([(r['memory_id'],r['revision'],r['text']) for r in result],[('new',2,'fresh')])
        self.assertAlmostEqual(result[0]['relevance'],1.)

    def test_changed_acl_and_transaction_rollback(self):
        self.add('one',[[1.,0.]])
        self.build()
        private = json.dumps({**META,'owner':'other','visibility':'private'})
        self.store.db.execute('UPDATE chunks SET metadata=?',(private,))
        self.store.db.rollback()
        self.assertEqual([r['memory_id'] for r in self.search(limit=1)],['one'])
        with self.store.db:
            self.store.db.execute('UPDATE chunks SET metadata=?',(private,))
        self.assertEqual(self.search(limit=1),[])

    def test_delta_cap_and_background_rebuild(self):
        self.add('base',[[0.,1.]])
        self.build()
        self.store.max_delta = 1
        self.add('new1',[[1.,0.]])
        self.add('new2',[[.8,.6]])
        with self.assertRaisesRegex(AnnIndexNotReady,'delta limit'):
            self.search()
        self.build()
        self.assertEqual([r['memory_id'] for r in self.search()],['new1','new2'])

    def test_other_database_cannot_use_snapshot(self):
        self.add('one',[[1.,0.]])
        self.build()
        other = AnnHybridSqliteStore(self.root/'other.db',self.root/'snapshots',Tokenizer())
        try:
            with self.assertRaisesRegex(AnnIndexNotReady,'another projection database'):
                other.search([1.,0.],1,ACL)
        finally:
            other.close()

    def test_hot_row_keeps_one_durable_delta_entry(self):
        self.add('one',[[1.,0.]])
        manifest = self.build()
        with self.store.db:
            for _ in range(256):
                self.store.db.execute('UPDATE chunks SET updated_at=updated_at+1')
        self.assertEqual(self.store.db.execute('SELECT COUNT(*) FROM ann_latest').fetchone()[0],1)
        dirty = self.store.db.execute('SELECT chunk_rowid FROM ann_latest WHERE seq>?',(manifest['seq'],)).fetchall()
        self.assertEqual(len(dirty),1)
        self.assertEqual([r['memory_id'] for r in self.search(limit=1)],['one'])

    def test_build_rejects_uncommitted_transaction_before_publication(self):
        self.add('old',[[-1.,0.]])
        original = self.build()
        self.store.db.execute('UPDATE chunks SET vector=?',(array('f',[1.,0.]).tobytes(),))
        try:
            with self.assertRaises((ValueError,RuntimeError)):
                self.build()
            self.assertTrue(self.store.db.in_transaction)
        finally:
            self.store.db.rollback()
        published = json.loads((self.root/'snapshots'/'manifest.json').read_text(encoding='utf-8'))
        self.assertEqual(published['generation'],original['generation'])
        self.add('new',[[1.,0.]])
        self.assertEqual([r['memory_id'] for r in self.search(limit=1)],['new'])

    def test_writer_during_multishard_build_is_visible_in_delta(self):
        self.add('updated',[[1.,0.]])
        for i in range(3): self.add('base%d'%i,[[.8,.6]])
        base = SqliteVectorStore(self.store.path)
        fired = []
        def progress(status):
            if not fired:
                fired.append(True)
                base.upsert('updated',2,['changed'],[[0.,1.]],META,'changed')
        try:
            manifest = self.build(shard_size=2,progress=progress)
        finally:
            base.close()
        self.assertTrue(fired)
        self.assertGreater(self.store.db.execute('SELECT seq FROM ann_clock').fetchone()[0],manifest['seq'])
        result = self.search((0.,1.),1)
        self.assertEqual((result[0]['memory_id'],result[0]['revision'],result[0]['text']),('updated',2,'changed'))

    def test_authority_acl_blocks_stale_shared_projection_before_rerank(self):
        from memory_engine import MemoryEngine
        from test_chat_path import event, fact, NOW
        from adapters.hybrid import HybridRAGAdapter
        from adapters.chat_path import ChatPath
        from adapters.sync import sync_once
        class Embedding:
            def cache_identity(self): return IDENTITY
            def embed(self, texts): return [[1.,0.] for _ in texts]
        class Reranker:
            backend = 'offline-audit'
            def __init__(self): self.seen = []
            def rerank(self, query, docs):
                self.seen.extend(docs)
                return [{'index':i,'score':.9} for i in range(len(docs))]
        engine = MemoryEngine(self.root/'authority.db')
        reranker = Reranker()
        try:
            adapter = HybridRAGAdapter(Embedding(),self.store,engine=engine,
                                       reranker=reranker,rerank_min_relevance=.5)
            engine.process_event(event(mid='private',facts=[fact(obj='alpha')]),NOW)
            self.assertEqual(sync_once(engine,adapter)['failed'],0)
            self.build()
            with engine.db:
                engine.db.execute("UPDATE memories SET visibility='private',owner='other' WHERE id='private'")
            report = ChatPath(engine,adapter).inject([{'content':'alpha'}],requester='reader',user_initiated=True)
            self.assertEqual(report['error'],'')
            self.assertEqual(report['injected'],[])
            self.assertEqual(reranker.seen,[])
        finally:
            engine.close()

    def test_database_clock_behind_snapshot_is_not_ready(self):
        self.add('one',[[1.,0.]])
        self.build()
        with self.store.db:
            self.store.db.execute('UPDATE ann_clock SET seq=0')
        with self.assertRaises(AnnIndexNotReady):
            self.search(limit=1)


if __name__=='__main__':
    unittest.main(verbosity=2)
