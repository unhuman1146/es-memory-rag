"""Explicit lossy i8/f16 exhaustive selection, then original-DB f64 rescore.

This is not f64 exact TopK: quantization and native shortlist boundary ties can
discard true neighbors. No HNSW, no changes to source f32 vectors. Explicitly
choose search_threads for the machine; the inherited default remains one.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import struct
from types import SimpleNamespace
import uuid

from .ann_store import AnnIndexNotReady
from .flat_native_store import RawFlatNativeHybridSqliteStore, _identity, _release, _validate_source_norms

QUANTIZATION = 'per-row-maxabs-rint-symmetric-i8-v1'
F16_QUANTIZATION = 'original-f32-direct-cast-f16-v1'


def quantize_i8(values, np):
    """Shared corpus/query algorithm; caller normalizes queries before this call."""
    values=np.asarray(values,dtype='float32')
    if values.ndim not in (1,2) or not np.isfinite(values).all():
        raise ValueError('finite f32 vector or matrix required for quantization')
    maximum=np.max(np.abs(values),axis=-1,keepdims=True)
    with np.errstate(over='ignore',invalid='ignore'):
        scale=np.divide(np.float32(127),maximum,out=np.zeros_like(maximum),where=maximum!=0)
        scaled=values*scale
    if not np.isfinite(scaled).all():
        scale=np.divide(127.,maximum.astype('float64'),out=np.zeros_like(maximum,dtype='float64'),where=maximum!=0)
        scaled=values.astype('float64')*scale
    return np.ascontiguousarray(np.clip(np.rint(scaled),-127,127),dtype='int8')


def cast_f16(values,np):
    """Direct source cast, never normalization or automatic precision fallback."""
    values=np.asarray(values,dtype='float32')
    if values.ndim not in (1,2) or not np.isfinite(values).all():
        raise ValueError('finite f32 vector or matrix required for f16 storage')
    with np.errstate(over='ignore',under='ignore',invalid='ignore'):
        stored=np.ascontiguousarray(values,dtype='<f2')
    if not np.isfinite(stored).all():
        raise ValueError('f16 cast produced non-finite values')
    if np.any(np.any(values!=0,axis=-1)&~np.any(stored!=0,axis=-1)):
        raise ValueError('f16 cast underflowed a nonzero row to zero')
    return stored


class _QuantizedShard:
    def __init__(self,matrix,rowids,np,search,storage_dtype):
        self.matrix,self.rowids,self.np,self.native_search=matrix,rowids,np,search
        self.storage_dtype=storage_dtype

    def __len__(self): return len(self.rowids)

    def search(self,query,count,threads=1,exact=True):
        if not exact: raise ValueError('quantized flat supports exhaustive i8 selection only')
        np=self.np
        if count==0 or not len(self):
            return SimpleNamespace(keys=np.empty(0,dtype='int64'),distances=np.empty(0,dtype='float32'))
        q64=np.asarray(query,dtype='float64')
        norm=float(np.linalg.norm(q64))
        if q64.ndim!=1 or len(q64)!=self.matrix.shape[1] or not np.isfinite(q64).all() or not np.isfinite(norm) or norm<=0:
            raise ValueError('finite nonzero query with snapshot dimension required')
        normalized=np.asarray(q64/norm,dtype='float32')
        q=quantize_i8(normalized,np) if self.storage_dtype=='i8' else cast_f16(normalized,np)
        expected_dtype=np.dtype('int8' if self.storage_dtype=='i8' else '<f2')
        if self.matrix.dtype!=q.dtype or q.dtype!=expected_dtype:
            raise ValueError('query/matrix dtype must match explicit storage precision')
        expected=min(count,len(self))
        matches=self.native_search(self.matrix,q,count=expected,metric='cos',exact=True,threads=threads,dtype=self.storage_dtype)
        positions=np.asarray(matches.keys); distances=np.asarray(matches.distances)
        if (positions.ndim!=1 or positions.dtype.kind not in 'iu' or len(positions)!=expected
                or distances.ndim!=1 or len(distances)!=expected or not np.isfinite(distances).all()
                or np.any(positions<0) or np.any(positions>=len(self))
                or len(np.unique(positions))!=expected):
            raise ValueError('invalid quantized native shortlist')
        return SimpleNamespace(keys=self.rowids[positions.astype(np.intp,copy=False)],distances=distances)

    def close(self):
        _release(self.matrix); _release(self.rowids)


class QuantizedFlatNativeHybridSqliteStore(RawFlatNativeHybridSqliteStore):
    representation_lossy=True

    def __init__(self,path,snapshot_dir,tokenizer=None,*,storage_dtype,**kwargs):
        if type(storage_dtype) is not str or storage_dtype not in ('i8','f16'):
            raise ValueError("explicit storage_dtype must be 'i8' or 'f16'; use RawFlat for f32")
        self.storage_dtype=storage_dtype
        self.FORMAT='raw-'+storage_dtype+'-native-v1'
        self.quantization=QUANTIZATION if storage_dtype=='i8' else F16_QUANTIZATION
        super().__init__(path,snapshot_dir,tokenizer=tokenizer,**kwargs)

    def build_flat(self,*args,**kwargs):
        raise ValueError('explicitly use build_quantized for lossy snapshots')

    def build_ann(self,*args,**kwargs):
        raise ValueError('use build_quantized; HNSW is not supported')

    def _validate_snapshot_search_policy(self):
        if self.approximate:
            raise ValueError('quantized flat requires exhaustive native selection')
        self._checked_manifest(self._manifest)

    def build_quantized(self,embedding_identity,*,batch_size=2048,progress=None):
        if self.db.in_transaction:
            raise ValueError('quantized publication requires committed source data')
        identity=_identity(embedding_identity)
        if type(batch_size) is not int or not 1<=batch_size<=65536:
            raise ValueError('batch_size must be in 1..65536')
        generation=uuid.uuid4().hex
        directory=self.snapshot_dir/generation; directory.mkdir()
        vector_filename='vectors.'+self.storage_dtype
        vector_path,key_path=directory/vector_filename,directory/'rowids.i64'
        vector_hash,key_hash,source_hash=hashlib.sha256(),hashlib.sha256(),hashlib.sha256()
        count,previous=0,0
        self.db.execute('SAVEPOINT quantized_flat_build')
        try:
            seq=self.db.execute('SELECT seq FROM ann_clock WHERE id=1').fetchone()[0]
            cursor=self.db.execute('SELECT rowid,vector,dim,metadata FROM chunks ORDER BY rowid')
            try:
                with vector_path.open('xb') as vectors,key_path.open('xb') as keys:
                    while rows:=cursor.fetchmany(batch_size):
                        matrix=self._np.empty((len(rows),identity['dim']),dtype='float32')
                        packed_keys=[]
                        for i,(key,blob,dim,metadata) in enumerate(rows):
                            if (type(key) is not int or not previous<key<=2**63-1 or dim!=identity['dim']
                                    or json.loads(metadata).get('_embedding_identity')!=identity):
                                raise ValueError('invalid source rowid/dimension/embedding identity')
                            values=self._np.frombuffer(blob,dtype='<f4')
                            if len(values)!=dim or not self._np.isfinite(values).all():
                                raise ValueError('invalid source f32 vector')
                            matrix[i]=values; source_hash.update(blob)
                            packed_keys.append(struct.pack('<q',key)); previous=key
                        _validate_source_norms(matrix,self._np)
                        stored=quantize_i8(matrix,self._np) if self.storage_dtype=='i8' else cast_f16(matrix,self._np)
                        payload=memoryview(stored).cast('B'); key_payload=b''.join(packed_keys)
                        vectors.write(payload); keys.write(key_payload)
                        vector_hash.update(payload); key_hash.update(key_payload)
                        count+=len(rows)
                        if progress: progress({'indexed':count})
                    if self.db.execute('SELECT seq FROM ann_clock WHERE id=1').fetchone()[0]!=seq:
                        raise ValueError('progress callback modified the builder connection')
                    vectors.flush(); keys.flush(); os.fsync(vectors.fileno()); os.fsync(keys.fileno())
            finally: cursor.close()
        except Exception:
            self.db.execute('ROLLBACK TO quantized_flat_build')
            raise
        finally: self.db.execute('RELEASE quantized_flat_build')
        manifest={'format':self.FORMAT,'database_id':self.database_id,'embedding_identity':identity,
            'dtype':self.storage_dtype,'representation_lossy':True,'source_dtype':'f32','quantization':self.quantization,
            'rowid_dtype':'i64','byte_order':'little','generation':generation,'seq':seq,'count':count,
            'vectors':generation+'/'+vector_filename,'rowids':generation+'/rowids.i64',
            'vectors_sha256':vector_hash.hexdigest(),'rowids_sha256':key_hash.hexdigest(),
            'source_vectors_sha256':source_hash.hexdigest()}
        temporary=directory/'manifest.pending'
        with temporary.open('x',encoding='utf-8') as output:
            json.dump(manifest,output,ensure_ascii=False,indent=2); output.flush(); os.fsync(output.fileno())
        prepared=self._prepare_manifest(manifest)
        try: os.replace(temporary,self.snapshot_dir/'manifest.json')
        except BaseException:
            self._retire_indexes(prepared[0])
            # A concurrent publisher may have committed; never restore old bytes.
            raise
        self._activate_prepared(prepared)
        return manifest

    def _checked_manifest(self,manifest):
        if (not isinstance(manifest,dict) or manifest.get('format')!=self.FORMAT
                or manifest.get('database_id')!=self.database_id or manifest.get('dtype')!=self.storage_dtype
                or manifest.get('representation_lossy') is not True or manifest.get('source_dtype')!='f32'
                or manifest.get('quantization')!=self.quantization or manifest.get('rowid_dtype')!='i64'
                or manifest.get('byte_order')!='little'):
            raise AnnIndexNotReady('incompatible quantized manifest/database/policy')
        try: _identity(manifest.get('embedding_identity'))
        except ValueError as exc: raise AnnIndexNotReady('invalid quantized embedding identity') from exc
        for name in ('count','seq'):
            if type(manifest.get(name)) is not int or manifest[name]<0:
                raise AnnIndexNotReady('invalid quantized count/sequence')
        generation=manifest.get('generation')
        if not isinstance(generation,str) or len(generation)!=32 or any(ch not in '0123456789abcdef' for ch in generation):
            raise AnnIndexNotReady('invalid quantized generation')
        for name in ('vectors_sha256','rowids_sha256','source_vectors_sha256'):
            digest=manifest.get(name)
            if not isinstance(digest,str) or len(digest)!=64 or any(ch not in '0123456789abcdef' for ch in digest):
                raise AnnIndexNotReady('invalid quantized/source checksum')
        paths=[]
        for field,filename in (('vectors','vectors.'+self.storage_dtype),('rowids','rowids.i64')):
            if manifest.get(field)!=generation+'/'+filename:
                raise AnnIndexNotReady('invalid quantized payload path')
            path=(self.snapshot_dir/manifest[field]).resolve()
            if not path.is_relative_to(self.snapshot_dir.resolve()):
                raise AnnIndexNotReady('quantized payload escapes snapshot directory')
            paths.append(path)
        return paths

    def _prepare_manifest(self,manifest):
        paths=self._checked_manifest(manifest)
        n,dim=manifest['count'],manifest['embedding_identity']['dim']
        expected=(n*dim*(1 if self.storage_dtype=='i8' else 2),n*8)
        try:
            if tuple(path.stat().st_size for path in paths)!=expected:
                raise AnnIndexNotReady('quantized payload size does not match manifest')
        except OSError as exc: raise AnnIndexNotReady('quantized payload is missing') from exc
        resident=sum(expected)<=self.resident_max_bytes
        loaded=[]
        try:
            vector_dtype='i1' if self.storage_dtype=='i8' else '<f2'
            for path,dtype,shape,name in ((paths[0],vector_dtype,(n,dim),'vectors_sha256'),(paths[1],'<i8',(n,),'rowids_sha256')):
                if n==0: data=self._np.empty(shape,dtype=dtype)
                elif resident: data=self._np.fromfile(path,dtype=dtype).reshape(shape)
                else: data=self._np.memmap(path,dtype=dtype,mode='r',shape=shape,order='C')
                loaded.append(data)
                if not data.flags.c_contiguous or not data.dtype.isnative:
                    raise AnnIndexNotReady('quantized payload must be native contiguous data')
                digest=hashlib.sha256(memoryview(data).cast('B') if data.size else b'').hexdigest()
                if digest!=manifest[name]: raise AnnIndexNotReady('quantized payload checksum mismatch')
            matrix,rowids=loaded
            if n and (rowids[0]<=0 or self._np.any(rowids[1:]<=rowids[:-1])):
                raise AnnIndexNotReady('quantized rowids must be positive, unique and increasing')
            for first in range(0,n,4096):
                block=matrix[first:first+4096]
                if self.storage_dtype=='i8':
                    maximum=self._np.max(self._np.abs(block.astype('int16')),axis=1)
                    if self._np.any((maximum!=0)&(maximum!=127)):
                        raise AnnIndexNotReady('i8 rows must be zero or have maxabs 127')
                elif not self._np.isfinite(block).all():
                    raise AnnIndexNotReady('f16 stored vectors must be finite')
            return ([_QuantizedShard(matrix,rowids,self._np,self._raw_search,self.storage_dtype)],manifest,resident)
        except BaseException:
            for data in loaded: _release(data)
            raise
