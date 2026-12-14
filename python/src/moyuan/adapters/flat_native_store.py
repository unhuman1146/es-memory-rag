"""Experimental f32 native exhaustive snapshots, without building HNSW.

Only snapshot publication/loading and the native shard interface differ from
AnnHybridSqliteStore. Its search, dirty overlay, ACL/refill, hydration and f64
shortlist rescoring remain unchanged. This is opt-in, never a production cap.
Snapshots contain unchanged source f32 bytes and explicit signed SQLite rowids.
Loading validates checksums once per immutable generation; query calls never
cast/copy the entire matrix. resident_max_bytes is a per-generation load policy,
not a process RSS hard limit. Preloading costs must be reported separately.
Nonzero snapshot vectors must have f64 L2 norms in [1e-6, 1e6]; zero vectors
retain zero-cosine semantics. Native exhaustive search uses f32 arithmetic:
near ties can fall outside its shortlist, so f64 rescoring does not guarantee
the same strict TopK as a full f64 scan. Source bytes are never normalized.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import struct
from types import SimpleNamespace
import uuid

from .ann_store import AnnHybridSqliteStore, AnnIndexNotReady


def _identity(identity):
    if (not isinstance(identity, dict) or set(identity) != {'provider', 'model', 'version', 'dim'}
            or type(identity['dim']) is not int or identity['dim'] <= 0
            or any(not isinstance(identity[x], str) or not identity[x] for x in ('provider', 'model', 'version'))):
        raise ValueError('explicit embedding identity and dimension required')
    return dict(identity)


def _release(array):
    mapping = getattr(array, '_mmap', None)
    if mapping is not None and not mapping.closed:
        mapping.close()


def _validate_source_norms(values, np, error=ValueError):
    """Bound native f32 norm arithmetic; allocation is at most one load block."""
    values64 = np.asarray(values, dtype='float64')
    norms = np.sqrt(np.einsum('...i,...i->...', values64, values64))
    if (not np.isfinite(norms).all()
            or np.any((norms != 0) & ((norms < 1e-6) | (norms > 1e6)))):
        raise error('nonzero flat source L2 norm must be within [1e-6, 1e6]')


class _FlatShard:
    """Adapt implicit native row positions to actual SQLite rowids."""
    def __init__(self, matrix, rowids, np, search):
        self.matrix, self.rowids = matrix, rowids
        self.np, self.native_search = np, search

    def __len__(self):
        return len(self.rowids)

    def search(self, query, count, threads=1, exact=True):
        if not exact:
            raise ValueError('raw flat snapshots only support native exhaustive search')
        if count == 0 or not len(self):
            return SimpleNamespace(keys=self.np.empty(0, dtype='int64'),
                                   distances=self.np.empty(0, dtype='float32'))
        # Only normalize the small query; the parent retains its original q64
        # for authoritative rescoring. Never cast/copy the entire matrix here.
        query64 = self.np.asarray(query, dtype='float64')
        norm = float(self.np.linalg.norm(query64))
        if query64.ndim != 1 or not self.np.isfinite(norm) or norm <= 0:
            raise ValueError('native flat query must have a finite nonzero norm')
        native_query = self.np.asarray(query64 / norm, dtype='float32')
        matches = self.native_search(self.matrix, native_query, count=min(count, len(self)),
                                     metric='cos', exact=True, threads=threads)
        positions = self.np.asarray(matches.keys)
        if (positions.ndim != 1 or positions.dtype.kind not in 'iu'
                or len(positions) != len(matches.distances)
                or self.np.any(positions < 0) or self.np.any(positions >= len(self))):
            raise ValueError('native exhaustive search returned invalid row positions')
        return SimpleNamespace(keys=self.rowids[positions.astype(self.np.intp, copy=False)],
                               distances=matches.distances)

    def close(self):
        _release(self.matrix)
        _release(self.rowids)


class RawFlatNativeHybridSqliteStore(AnnHybridSqliteStore):
    """Opt-in raw flat snapshot backend; caller chooses any preload byte budget.

    Example: resident_max_bytes=8*1024**3 is an experiment setting, not a default.
    No graph is constructed. Snapshot paths must be separate from .usearch paths.
    """
    FORMAT = 'raw-flat-native-v1'

    def __init__(self, path, snapshot_dir, tokenizer=None, **kwargs):
        if kwargs.get('approximate', False) is not False:
            raise ValueError('raw flat snapshots cannot enable approximate search')
        kwargs['approximate'] = False
        from usearch.index import search
        self._raw_search = search
        super().__init__(path, snapshot_dir, tokenizer=tokenizer, **kwargs)

    def build_ann(self, *args, **kwargs):
        raise ValueError('use build_flat; this backend never constructs HNSW')

    def build_flat(self, embedding_identity, *, batch_size=2048, progress=None):
        """Stream one SQLite read snapshot; commit immutable files before manifest.

        Progress callbacks are observers. Other SQLite connections may write in
        WAL mode: their newer sequences remain in the inherited exact delta.
        Preparation and publication failures keep the old manifest and resident
        generation. Successful os.replace is the publication commit point;
        all fallible payload loading/validation happens before it.
        """
        if self.db.in_transaction:
            raise ValueError('flat publication requires committed source data')
        identity = _identity(embedding_identity)
        if type(batch_size) is not int or not 1 <= batch_size <= 65536:
            raise ValueError('batch_size must be in 1..65536')
        generation = uuid.uuid4().hex
        directory = self.snapshot_dir / generation
        directory.mkdir()
        vector_path, key_path = directory / 'vectors.f32', directory / 'rowids.i64'
        vector_hash, key_hash = hashlib.sha256(), hashlib.sha256()
        count, previous = 0, 0
        self.db.execute('SAVEPOINT raw_flat_build')
        try:
            seq = self.db.execute('SELECT seq FROM ann_clock WHERE id=1').fetchone()[0]
            cursor = self.db.execute('SELECT rowid,vector,dim,metadata FROM chunks ORDER BY rowid')
            try:
                with vector_path.open('xb') as vectors, key_path.open('xb') as keys:
                    while rows := cursor.fetchmany(batch_size):
                        for key, blob, dim, metadata in rows:
                            if (type(key) is not int or not previous < key <= 2**63-1
                                    or dim != identity['dim']
                                    or json.loads(metadata).get('_embedding_identity') != identity):
                                raise ValueError('invalid source key/dimension/embedding identity')
                            values = self._np.frombuffer(blob, dtype='<f4')
                            if len(values) != dim or not self._np.isfinite(values).all():
                                raise ValueError('invalid source f32 vector')
                            _validate_source_norms(values, self._np)
                            packed_key = struct.pack('<q', key)
                            vectors.write(blob); keys.write(packed_key)
                            vector_hash.update(blob); key_hash.update(packed_key)
                            count += 1
                            previous = key
                        if progress:
                            progress({'indexed': count})
                    if self.db.execute('SELECT seq FROM ann_clock WHERE id=1').fetchone()[0] != seq:
                        raise ValueError('progress callback modified the builder connection')
                    vectors.flush(); keys.flush()
                    os.fsync(vectors.fileno()); os.fsync(keys.fileno())
            finally:
                cursor.close()
        except Exception:
            self.db.execute('ROLLBACK TO raw_flat_build')
            raise
        finally:
            self.db.execute('RELEASE raw_flat_build')
        manifest = {'format': self.FORMAT, 'database_id': self.database_id,
            'embedding_identity': identity, 'dtype': 'f32', 'rowid_dtype': 'i64', 'byte_order': 'little',
            'generation': generation, 'seq': seq, 'count': count,
            'vectors': generation + '/vectors.f32', 'rowids': generation + '/rowids.i64',
            'vectors_sha256': vector_hash.hexdigest(), 'rowids_sha256': key_hash.hexdigest()}
        temporary = directory / 'manifest.pending'
        with temporary.open('x', encoding='utf-8') as output:
            json.dump(manifest, output, ensure_ascii=False, indent=2)
            output.flush()
            os.fsync(output.fileno())
        prepared = self._prepare_manifest(manifest)
        try:
            os.replace(temporary, self.snapshot_dir / 'manifest.json')
        except BaseException:
            self._retire_indexes(prepared[0])
            # Never restore an old manifest: another builder may have published.
            raise
        self._activate_prepared(prepared)
        return manifest

    def _checked_manifest(self, manifest):
        if (not isinstance(manifest, dict) or manifest.get('format') != self.FORMAT
                or manifest.get('database_id') != self.database_id
                or manifest.get('dtype') != 'f32' or manifest.get('rowid_dtype') != 'i64'
                or manifest.get('byte_order') != 'little'):
            raise AnnIndexNotReady('incompatible flat manifest/database identity')
        try:
            _identity(manifest.get('embedding_identity'))
        except ValueError as exc:
            raise AnnIndexNotReady('invalid flat embedding identity') from exc
        for name in ('count', 'seq'):
            if type(manifest.get(name)) is not int or manifest[name] < 0:
                raise AnnIndexNotReady('invalid flat count/sequence')
        generation = manifest.get('generation')
        if (not isinstance(generation, str) or len(generation) != 32
                or any(ch not in '0123456789abcdef' for ch in generation)):
            raise AnnIndexNotReady('invalid flat generation')
        paths = []
        for field, filename in (('vectors', 'vectors.f32'), ('rowids', 'rowids.i64')):
            if manifest.get(field) != generation + '/' + filename:
                raise AnnIndexNotReady('invalid flat payload path')
            path = (self.snapshot_dir / manifest[field]).resolve()
            if not path.is_relative_to(self.snapshot_dir.resolve()):
                raise AnnIndexNotReady('flat payload escapes snapshot directory')
            digest = manifest.get(field + '_sha256')
            if (not isinstance(digest, str) or len(digest) != 64
                    or any(ch not in '0123456789abcdef' for ch in digest)):
                raise AnnIndexNotReady('invalid flat payload checksum')
            paths.append(path)
        return paths

    def _load_manifest(self):
        try:
            manifest = json.loads((self.snapshot_dir / 'manifest.json').read_text(encoding='utf-8'))
        except (OSError, ValueError) as exc:
            raise AnnIndexNotReady('a valid flat manifest must be published before retrieval') from exc
        self._checked_manifest(manifest)
        if self._manifest and manifest['generation'] == self._manifest['generation']:
            if manifest != self._manifest:
                raise AnnIndexNotReady('published flat generation was modified')
            return
        self._activate_prepared(self._prepare_manifest(manifest))

    def _prepare_manifest(self, manifest):
        """Validate/load a generation without changing public or active state."""
        paths = self._checked_manifest(manifest)
        n, dim = manifest['count'], manifest['embedding_identity']['dim']
        expected = (n * dim * 4, n * 8)
        try:
            if tuple(path.stat().st_size for path in paths) != expected:
                raise AnnIndexNotReady('flat payload size does not match manifest')
        except OSError as exc:
            raise AnnIndexNotReady('flat payload is missing') from exc
        resident = sum(expected) <= self.resident_max_bytes
        loaded = []
        try:
            for path, dtype, shape in ((paths[0], '<f4', (n, dim)), (paths[1], '<i8', (n,))):
                if n == 0:
                    data = self._np.empty(shape, dtype=dtype)
                elif resident:
                    data = self._np.fromfile(path, dtype=dtype).reshape(shape)
                else:
                    data = self._np.memmap(path, dtype=dtype, mode='r', shape=shape, order='C')
                loaded.append(data)
                if not data.flags.c_contiguous or not data.dtype.isnative:
                    raise AnnIndexNotReady('flat payload must be native-endian contiguous data')
                digest = hashlib.sha256(memoryview(data).cast('B') if data.size else b'').hexdigest()
                name = 'vectors_sha256' if len(loaded) == 1 else 'rowids_sha256'
                if digest != manifest[name]:
                    raise AnnIndexNotReady('flat payload checksum mismatch')
            matrix, rowids = loaded
            if n and (rowids[0] <= 0 or self._np.any(rowids[1:] <= rowids[:-1])):
                raise AnnIndexNotReady('flat rowids must be positive, unique and increasing')
            for first in range(0, n, 4096):
                block = matrix[first:first+4096]
                if not self._np.isfinite(block).all():
                    raise AnnIndexNotReady('flat vectors must be finite')
                _validate_source_norms(block, self._np, AnnIndexNotReady)
            # Prepare the activation container too, before the publication point.
            prepared = ([_FlatShard(matrix, rowids, self._np, self._raw_search)], manifest, resident)
        except BaseException:
            for data in loaded:
                _release(data)
            raise
        return prepared

    @staticmethod
    def _retire_indexes(indexes):
        for index in indexes:
            try:
                index.close()
            except (BufferError, OSError):
                # An exported mmap view can outlive the store's reference. Its
                # owner/GC releases it later; retirement cannot undo a commit.
                pass

    def _activate_prepared(self, prepared):
        previous = self._indexes
        self._indexes, self._manifest, self.resident = prepared
        self._retire_indexes(previous)

    def close(self):
        for index in self._indexes:
            index.close()
        super().close()
