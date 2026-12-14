"""Independent tiny i8/f16 snapshot boundary checks; scratch data only on E:."""
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from adapters.quantized_flat_store import QuantizedFlatNativeHybridSqliteStore as Store
from adapters.ann_store import AnnIndexNotReady
from adapters.vector_store import SqliteVectorStore

IDENTITY=dict(provider='independent',model='two',version='1',dim=2)
META=dict(_embedding_identity=IDENTITY,visibility='shared',owner='alice')
ACL=dict(_embedding_identity=IDENTITY,owner='alice',_distinct_memories=True)

class Tokenizer:
    identity='quantized-independent-audit'
    def tokens(self,text): return str(text).split()

class QuantizedAudit(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='quantized-audit-',dir=tempfile.gettempdir())
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)

    def open(self,mode,name=None,**options):
        folder=self.root/(name or mode);folder.mkdir(exist_ok=True)
        store=Store(folder/'index.db',folder/'snapshot',Tokenizer(),storage_dtype=mode,oversample=1,**options)
        self.addCleanup(store.close)
        return store

    def add(self,store,mid,vector,metadata=None):
        store.upsert(mid,1,[mid],[vector],metadata or META,'hash-'+mid)

    def compare(self,store,query=(1.,0.),limit=3):
        got=store.search(query,limit,ACL)
        expected=SqliteVectorStore.search(store,query,limit,ACL)
        self.assertEqual([(x['memory_id'],x['revision']) for x in got],[(x['memory_id'],x['revision']) for x in expected])
        for a,b in zip(got,expected): self.assertAlmostEqual(a['relevance'],b['relevance'],places=7)
        return got

    def test_sparse_large_rowids_reuse_and_zero_negative_order_both_precisions(self):
        for mode in ('i8','f16'):
            with self.subTest(mode=mode):
                store=self.open(mode)
                for mid,vec in [('a',[.8,.6]),('best',[1.,0.]),('zero',[0.,0.]),('negative',[-1.,0.])]:
                    self.add(store,mid,vec)
                keys=[17,2**53+11,2**53+33,2**63-1]
                with store.db:
                    for mid,key in zip(['a','best','zero','negative'],keys):
                        store.db.execute('UPDATE chunks SET rowid=? WHERE memory_id=?',(key,mid))
                manifest=store.build_quantized(IDENTITY)
                self.assertEqual(struct.unpack('<qqqq',(store.snapshot_dir/manifest['rowids']).read_bytes()),tuple(keys))
                self.assertEqual(self.compare(store,limit=1)[0]['memory_id'],'best')
                with store.db:
                    store.db.execute("DELETE FROM chunks WHERE memory_id='best'")
                    store.db.execute("UPDATE chunks SET rowid=?,revision=2,vector=? WHERE memory_id='a'",
                                     (keys[1],struct.pack('<ff',-1.,0.)))
                self.assertEqual(self.compare(store,limit=1)[0]['memory_id'],'zero')
                self.compare(store,query=(0.,0.),limit=3)

    def test_concurrent_old_writer_stays_outside_snapshot_hash_and_enters_delta(self):
        for mode in ('i8','f16'):
            with self.subTest(mode=mode):
                store=self.open(mode)
                self.add(store,'a',[1.,0.]);self.add(store,'b',[0.,1.])
                old_hash=hashlib.sha256(b''.join(r[0] for r in store.db.execute('SELECT vector FROM chunks ORDER BY rowid'))).hexdigest()
                writer=SqliteVectorStore(store.path)
                called=[]
                def change(_):
                    if not called:
                        called.append(True)
                        writer.upsert('a',2,['changed'],[[-1.,0.]],META,'changed')
                        writer.upsert('c',1,['new'],[[.9,.1]],META,'new')
                try:
                    manifest=store.build_quantized(IDENTITY,batch_size=1,progress=change)
                    self.assertEqual(manifest['count'],2)
                    self.assertEqual(manifest['source_vectors_sha256'],old_hash)
                    self.assertEqual(self.compare(store)[0]['memory_id'],'c')
                finally:writer.close()

    def test_acl_and_duplicate_chunks_force_native_refill_for_both_precisions(self):
        for mode in ('i8','f16'):
            with self.subTest(mode=mode):
                store=self.open(mode)
                self.add(store,'private',[1.,0.],dict(META,visibility='private',owner='bob'))
                store.upsert('many',1,['many']*5,[[.99,.01]]*5,META,'many')
                self.add(store,'next',[.8,.6]);self.add(store,'last',[0.,1.])
                store.build_quantized(IDENTITY)
                shard=store._indexes[0];native=shard.native_search;counts=[]
                def spy(*args,**kwargs):
                    counts.append(kwargs['count']);return native(*args,**kwargs)
                shard.native_search=spy
                self.assertEqual([x['memory_id'] for x in self.compare(store,limit=2)],['many','next'])
                self.assertGreater(len(counts),1)

    def test_real_native_entry_has_same_resident_or_mmap_matrix_and_explicit_dtype_threads(self):
        import usearch.index as native
        for mode in ('i8','f16'):
            for budget in (0,1024):
                with self.subTest(mode=mode,budget=budget):
                    store=self.open(mode,mode+str(budget),resident_max_bytes=budget,search_threads=2)
                    self.add(store,'a',[1.,0.]);self.add(store,'b',[0.,1.])
                    store.build_quantized(IDENTITY)
                    self.assertEqual(store.resident,budget!=0)
                    matrix=store._indexes[0].matrix;compiled=native._exact_search;seen=[]
                    def wrapper(dataset,query,*args,**kwargs):
                        self.assertIs(dataset,matrix)
                        self.assertEqual(dataset.__array_interface__['data'][0],matrix.__array_interface__['data'][0])
                        self.assertEqual(query.dtype,matrix.dtype)
                        self.assertEqual(kwargs['threads'],2)
                        self.assertEqual(kwargs['metric_kind'],native.MetricKind.Cos)
                        seen.append(True);return compiled(dataset,query,*args,**kwargs)
                    with patch.object(native,'_exact_search',new=wrapper):self.compare(store,limit=1)
                    self.assertEqual(len(seen),1)

    def test_resigned_invalid_quantized_payload_rejected_after_reopen(self):
        for mode,bad_payload in [('i8',bytes([128,0])),('f16',struct.pack('<ee',float('nan'),0.))]:
            with self.subTest(mode=mode):
                store=self.open(mode);self.add(store,'a',[1.,0.]);manifest=store.build_quantized(IDENTITY)
                store.close()
                (store.snapshot_dir/manifest['vectors']).write_bytes(bad_payload)
                manifest['vectors_sha256']=hashlib.sha256(bad_payload).hexdigest()
                (store.snapshot_dir/'manifest.json').write_text(json.dumps(manifest))
                reopened=self.open(mode)
                with self.assertRaises(AnnIndexNotReady):reopened.search([1.,0.],1,ACL)

    def test_partial_mmap_load_failure_releases_only_new_generation(self):
        for mode in ('i8','f16'):
            with self.subTest(mode=mode):
                store=self.open(mode,resident_max_bytes=0)
                self.add(store,'a',[1.,0.]);old=store.build_quantized(IDENTITY)
                old_matrix=store._indexes[0].matrix
                mmap,opened=store._np.memmap,[]
                def fail_second(*args,**kwargs):
                    if opened:raise MemoryError('injected second mapping failure')
                    result=mmap(*args,**kwargs);opened.append(result);return result
                with patch.object(store._np,'memmap',new=fail_second):
                    with self.assertRaises(MemoryError):store.build_quantized(IDENTITY)
                self.assertTrue(opened[0]._mmap.closed)
                self.assertFalse(old_matrix._mmap.closed)
                self.assertEqual(json.loads((store.snapshot_dir/'manifest.json').read_text()),old)
                self.compare(store,limit=1)

    def test_f16_supported_magnitudes_and_extreme_query_scaling(self):
        for magnitude in (2e-6,65000.):
            store=self.open('f16','f16-'+str(magnitude))
            for i in range(5):self.add(store,'decoy'+str(i),[.8,.6])
            self.add(store,'best',[magnitude,0.]);store.build_quantized(IDENTITY)
            for q in ((1.,0.),(1e-30,0.),(1e20,0.)):
                self.assertEqual(self.compare(store,query=q,limit=1)[0]['memory_id'],'best')


if __name__=='__main__':unittest.main(verbosity=2)
