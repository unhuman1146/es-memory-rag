"""Tiny i8 correctness/limitations tests. No scale throughput or semantic claims."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from adapters.ann_store import AnnHybridSqliteStore, AnnIndexNotReady
from adapters.flat_native_store import RawFlatNativeHybridSqliteStore
from adapters.quantized_flat_store import QuantizedFlatNativeHybridSqliteStore, quantize_i8, cast_f16, QUANTIZATION, F16_QUANTIZATION
from adapters.vector_store import SqliteVectorStore

IDENTITY={'provider':'i8-test','model':'two-dimensional','version':'1','dim':2}
META={'_embedding_identity':IDENTITY,'visibility':'shared','owner':'reader'}
ACL={'_embedding_identity':IDENTITY,'owner':'reader','requester':'reader','_distinct_memories':True}


class Tokenizer:
    identity='i8-tests-tokenizer'
    def tokens(self,text): return str(text).lower().split()


@unittest.skipUnless(importlib.util.find_spec('usearch') and importlib.util.find_spec('numpy'),'native dependencies')
class QuantizedTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='i8-flat-tests-',dir=tempfile.gettempdir())
        self.root=Path(self.tmp.name)
        self.store=self.open_store()

    def open_store(self,**kwargs):
        kwargs.setdefault('storage_dtype','i8')
        return QuantizedFlatNativeHybridSqliteStore(self.root/'index.db',self.root/'snapshots',Tokenizer(),
                                                    oversample=1,max_delta=64,**kwargs)

    def tearDown(self):
        self.store.close(); self.tmp.cleanup()

    def add(self,mid,vector,revision=1,metadata=None):
        self.store.upsert(mid,revision,[mid],[vector],META if metadata is None else metadata,'hash-'+mid)

    def search(self,q=(1.,0.),limit=2): return self.store.search(q,limit,ACL)
    def manifest(self): return json.loads((self.root/'snapshots'/'manifest.json').read_text())
    def build(self,**kw): return self.store.build_quantized(IDENTITY,**kw)

    def test_quantizer_zero_sign_rounding_and_source_bytes_unchanged(self):
        import numpy as np
        np.testing.assert_array_equal(quantize_i8(np.array([[0,0],[1,-.5],[-1,.5]],dtype='f4'),np),[[0,0],[127,-64],[-127,64]])
        self.add('a',[1.,-.5]); self.add('zero',[0.,0.])
        before=list(self.store.db.execute('SELECT rowid,vector FROM chunks ORDER BY rowid'))
        manifest=self.build(batch_size=1)
        self.assertEqual(before,list(self.store.db.execute('SELECT rowid,vector FROM chunks ORDER BY rowid')))
        self.assertEqual(manifest['source_vectors_sha256'],hashlib.sha256(b''.join(r[1] for r in before)).hexdigest())
        self.assertEqual(manifest['dtype'],'i8'); self.assertIs(manifest['representation_lossy'],True)
        self.assertEqual(manifest['quantization'],QUANTIZATION)
        self.assertEqual((self.root/'snapshots'/manifest['vectors']).read_bytes(),bytes([127,192,0,0]))

    def test_native_i8_dtype_cos_explicit32_and_raw_rescore(self):
        import numpy as np
        self.store.close(); self.store=self.open_store(search_threads=32)
        self.add('one',[3.,4.]); self.add('two',[1.,0.]); self.add('zero',[0.,0.])
        self.build()
        shard=self.store._indexes[0]; native=shard.native_search; calls=[]
        def spy(matrix,q,**kw):
            self.assertIs(matrix,shard.matrix)
            self.assertEqual(matrix.dtype,np.dtype('int8')); self.assertEqual(q.dtype,matrix.dtype)
            np.testing.assert_array_equal(q,[95,127])
            self.assertEqual(kw['threads'],32); self.assertEqual(kw['metric'],'cos')
            self.assertEqual(kw['dtype'],'i8'); self.assertIs(kw['exact'],True)
            calls.append(kw); return native(matrix,q,**kw)
        shard.native_search=spy
        result=self.search([3.,4.],3)
        self.assertTrue(calls); self.assertEqual(result[0]['memory_id'],'one')
        self.assertAlmostEqual(result[0]['relevance'],1.)
        self.assertAlmostEqual(next(x['relevance'] for x in result if x['memory_id']=='two'),.6)

    def test_more_than_135_rows_exhibits_lossy_selection_not_f64_exact(self):
        for i in range(199): self.add('d%03d'%i,[1.,0.])
        self.add('true-best',[1.,.004])
        self.store.oversample=9  # 15*9=135 native candidates; 200 source rows.
        self.build()
        query=[1.,.00392]
        result=self.search(query,15)
        exact=SqliteVectorStore.search(self.store,query,15,ACL)
        self.assertEqual(exact[0]['memory_id'],'true-best')
        self.assertNotIn('true-best',[r['memory_id'] for r in result])
        self.assertEqual(len(result),15)

    def test_overlay_revision_deletion_acl_and_refill_remain_active(self):
        self.add('best',[1.,0.]); self.add('second',[.8,.6]); self.add('third',[0.,1.])
        self.build()
        # Old SQLite writer's triggers remain authoritative to the inherited overlay.
        writer=SqliteVectorStore(self.root/'index.db')
        try:
            writer.upsert('best',2,['changed'],[[-1.,0.]],META,'new-hash')
            with writer.db:
                writer.db.execute('UPDATE chunks SET metadata=? WHERE memory_id=?',
                    (json.dumps(dict(META,visibility='private',owner='other')),'second'))
            result=self.search(limit=2)
            self.assertEqual([r['memory_id'] for r in result],['third','best'])
            self.assertEqual(result[1]['revision'],2); self.assertEqual(result[1]['projection_hash'],'new-hash')
            with writer.db: writer.db.execute('DELETE FROM chunks WHERE memory_id=?',('third',))
            self.assertEqual([r['memory_id'] for r in self.search(limit=1)],['best'])
        finally: writer.close()

    def test_manifest_policy_source_hash_and_database_binding(self):
        self.add('one',[1.,0.]); manifest=self.build()
        for field,value in [('dtype','f32'),('representation_lossy',False),('source_dtype','i8'),
                            ('quantization','unknown'),('source_vectors_sha256',None),('database_id','other')]:
            with self.subTest(field=field),self.assertRaises(AnnIndexNotReady):
                self.store._checked_manifest(dict(manifest,**{field:value}))
        # Same-generation manifest edits, including valid-looking source hashes,
        # cannot silently alter a reader's already-loaded provenance.
        changed=dict(manifest,source_vectors_sha256='0'*64)
        (self.root/'snapshots'/'manifest.json').write_text(json.dumps(changed))
        with self.assertRaises(AnnIndexNotReady): self.search(limit=1)
        (self.root/'snapshots'/'manifest.json').write_text(json.dumps(manifest))
        other=QuantizedFlatNativeHybridSqliteStore(self.root/'other.db',self.root/'snapshots',Tokenizer(),storage_dtype='i8')
        try:
            with self.assertRaises(AnnIndexNotReady): other.search([1.,0.],1,ACL)
        finally: other.close()

    def test_default_f32_backends_refuse_i8_and_quantized_has_explicit_builder(self):
        self.add('one',[1.,0.]); self.build()
        for backend in (AnnHybridSqliteStore,RawFlatNativeHybridSqliteStore):
            other=backend(self.root/'index.db',self.root/'snapshots',Tokenizer())
            try:
                with self.assertRaises(AnnIndexNotReady): other.search([1.,0.],1,ACL)
                other._manifest={'dtype':'i8'}
                with self.assertRaises(ValueError): other._validate_snapshot_search_policy()
            finally: other.close()
        with self.assertRaises(ValueError): self.store.build_flat(IDENTITY)
        with self.assertRaises(ValueError): self.store.build_ann(IDENTITY)
        self.assertIs(QuantizedFlatNativeHybridSqliteStore.search,AnnHybridSqliteStore.search)

    def test_load_and_publish_failures_preserve_old_generation(self):
        self.add('one',[1.,0.]); old=self.build(); old_index=self.store._indexes[0]
        with patch.object(self.store._np,'fromfile',side_effect=MemoryError('test allocation')):
            with self.assertRaises(MemoryError): self.build()
        self.assertEqual(self.manifest(),old); self.assertIs(self.store._indexes[0],old_index)
        with patch('adapters.quantized_flat_store.os.replace',side_effect=OSError('test publication')):
            with self.assertRaises(OSError): self.build()
        self.assertEqual(self.manifest(),old); self.assertIs(self.store._indexes[0],old_index)
        self.assertEqual(self.search(limit=1)[0]['memory_id'],'one')

    def test_failed_publisher_never_restores_over_competitor(self):
        self.add('one',[1.,0.]); old=self.build(); other=self.open_store()
        original=os.replace; nested=[]; published=[]
        def competitor(source,target):
            if nested: return original(source,target)
            nested.append(True)
            other.upsert('two',1,['two'],[[0.,1.]],META,'hash-two')
            published.append(other.build_quantized(IDENTITY))
            raise OSError('first publisher failed after competitor succeeded')
        try:
            with patch('adapters.quantized_flat_store.os.replace',side_effect=competitor):
                with self.assertRaises(OSError): self.build()
            self.assertEqual(self.store._manifest,old)
            self.assertEqual(self.manifest(),published[0])
            self.assertEqual(len(self.search(limit=2)),2)
        finally: other.close()

    def test_mmap_resident_and_empty_snapshot(self):
        empty=self.build(); self.assertEqual(empty['count'],0); self.assertEqual(self.search(),[])
        self.add('a',[1.,0.]); self.add('b',[0.,1.]); self.build()
        for budget,resident in ((0,False),(1024,True)):
            self.store.close(); self.store=self.open_store(resident_max_bytes=budget)
            self.assertEqual([r['memory_id'] for r in self.search()],['a','b'])
            self.assertIs(self.store.resident,resident)

    def test_same_connection_writer_callback_rolls_back_without_publication(self):
        self.add('a',[1.,0.]); old=self.build()
        def mutate(_): self.store.db.execute("UPDATE chunks SET vector=? WHERE memory_id='a'",(self.store._np.array([0.,1.],dtype='f4').tobytes(),))
        with self.assertRaisesRegex(ValueError,'callback'): self.build(progress=mutate)
        self.assertEqual(self.manifest(),old); self.assertFalse(self.store.db.in_transaction)
        self.assertAlmostEqual(self.search(limit=1)[0]['relevance'],1.)

    def test_storage_choice_required_and_invalid_choice_never_creates_db(self):
        db=self.root/'unused.db'; snapshot=self.root/'unused'
        with self.assertRaises(TypeError): QuantizedFlatNativeHybridSqliteStore(db,snapshot,Tokenizer())
        for value in ('f32','auto',None,8):
            with self.assertRaises(ValueError):
                QuantizedFlatNativeHybridSqliteStore(db,snapshot,Tokenizer(),storage_dtype=value)
            self.assertFalse(db.exists()); self.assertFalse(snapshot.exists())

    def test_f16_source_direct_cast_zero_negative_and_query_dtype(self):
        import numpy as np
        self.store.close(); self.store=self.open_store(storage_dtype='f16',search_threads=32)
        self.add('positive',[3.,4.]); self.add('negative',[-3.,-4.]); self.add('zero',[0.,0.])
        original=list(self.store.db.execute('SELECT vector FROM chunks ORDER BY rowid'))
        manifest=self.build()
        self.assertEqual(manifest['format'],'raw-f16-native-v1'); self.assertEqual(manifest['dtype'],'f16')
        self.assertEqual(manifest['quantization'],F16_QUANTIZATION)
        expected=np.array([[3,4],[-3,-4],[0,0]],dtype='<f2').tobytes()
        self.assertEqual((self.root/'snapshots'/manifest['vectors']).read_bytes(),expected)
        self.assertEqual(original,list(self.store.db.execute('SELECT vector FROM chunks ORDER BY rowid')))
        shard=self.store._indexes[0]; native=shard.native_search; calls=[]
        def spy(matrix,q,**kw):
            self.assertEqual(matrix.dtype,np.dtype('<f2')); self.assertEqual(q.dtype,matrix.dtype)
            np.testing.assert_array_equal(q,np.asarray([.6,.8],dtype='<f2'))
            self.assertEqual(kw['dtype'],'f16'); self.assertEqual(kw['metric'],'cos'); self.assertEqual(kw['threads'],32)
            self.assertIs(kw['exact'],True); calls.append(kw); return native(matrix,q,**kw)
        shard.native_search=spy
        result=self.search([3.,4.],3)
        self.assertTrue(calls)
        self.assertEqual([x['memory_id'] for x in result],['positive','zero','negative'])
        self.assertEqual([round(x['relevance'],8) for x in result],[1.,0.,-1.])
        self.assertEqual(len(self.search([0.,0.],3)),3)

    def test_storage_manifests_cannot_be_mixed_or_reinterpreted(self):
        self.add('a',[1.,0.]); i8=self.build()
        self.store.close(); self.store=self.open_store(storage_dtype='f16')
        with self.assertRaises(AnnIndexNotReady): self.search(limit=1)
        f16=self.build()
        self.assertNotEqual(i8['format'],f16['format'])
        self.store.close(); self.store=self.open_store(storage_dtype='i8')
        with self.assertRaises(AnnIndexNotReady): self.search(limit=1)

    def test_f16_rejects_overflow_and_whole_row_underflow_without_replacing_old(self):
        import numpy as np
        self.store.close(); self.store=self.open_store(storage_dtype='f16')
        self.add('a',[1.,0.]); old=self.build()
        self.add('large',[70000.,0.])
        with self.assertRaisesRegex(ValueError,'non-finite'): self.build()
        self.assertEqual(self.manifest(),old)
        with self.assertRaisesRegex(ValueError,'underflow'):
            cast_f16(np.full((1,4096),2e-8,dtype='f4'),np)
        # A real builder source can pass original norm bounds yet cast to zero.
        with self.store.db:
            self.store.db.execute('DELETE FROM chunks')
        identity=dict(IDENTITY,dim=4096)
        self.store.upsert('tiny',1,['tiny'],[[2e-8]*4096],dict(META,_embedding_identity=identity),'tiny-hash')
        with self.assertRaisesRegex(ValueError,'underflow'): self.store.build_quantized(identity)
        self.assertEqual(self.manifest(),old)


if __name__=='__main__': unittest.main(verbosity=2)
