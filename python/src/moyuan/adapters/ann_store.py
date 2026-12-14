"""Optional native vector snapshots with a durable SQLite change overlay.

The authoritative engine still owns permissions/revisions. Native float32
exhaustive search is the default. ANN requires approximate=True and independent
quality validation; rescoring an ANN shortlist does not recover missed items.
Small snapshots may reside in RAM; larger ones use file mappings.
Old SQLite writers remain visible through SQL triggers and a bounded exact delta.
"""
from __future__ import annotations

import heapq
import json
import math
import os
from pathlib import Path
import time
import uuid

from .keyword_store import HybridSqliteStore


class AnnIndexNotReady(RuntimeError):
    pass


class AnnHybridSqliteStore(HybridSqliteStore):
    def __init__(self, path, snapshot_dir, tokenizer=None, *, max_delta=4096,
                 oversample=4, expansion_search=512, max_candidates=65536,
                 approximate=False, resident_max_bytes=512*1024*1024,
                 projection_cache_kib=65536, search_threads=1):
        if type(search_threads) is not int or search_threads <= 0:
            raise ValueError('search_threads must be a positive integer')
        self.search_threads = search_threads
        # Missing native dependency must not mutate the database.
        from usearch.index import Index
        import numpy as np
        self._Index, self._np = Index, np
        if type(max_delta) is not int or max_delta < 0:
            raise ValueError('max_delta must be nonnegative')
        if type(oversample) is not int or oversample < 1:
            raise ValueError('oversample must be positive')
        self.max_delta, self.oversample = max_delta, oversample
        if type(max_candidates) is not int or max_candidates <= 0:
            raise ValueError('max_candidates must be positive')
        self.max_candidates = max_candidates
        if type(expansion_search) is not int or expansion_search <= 0:
            raise ValueError('expansion_search must be positive')
        self.expansion_search = expansion_search
        if type(approximate) is not bool or type(resident_max_bytes) is not int or resident_max_bytes < 0:
            raise ValueError('explicit approximate flag and nonnegative resident byte limit required')
        self.approximate, self.resident_max_bytes = approximate, resident_max_bytes
        self.resident = False
        if type(projection_cache_kib) is not int or projection_cache_kib <= 0:
            raise ValueError('projection_cache_kib must be positive')
        self.snapshot_dir = Path(snapshot_dir)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self._loaded_path, self._manifest, self._indexes = None, None, []
        super().__init__(path, tokenizer=tokenizer)
        self.db.execute('PRAGMA cache_size=-%d' % projection_cache_kib)
        self.db.executescript('''
CREATE TABLE IF NOT EXISTS ann_meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS ann_clock(id INTEGER PRIMARY KEY CHECK(id=1), seq INTEGER NOT NULL);
INSERT OR IGNORE INTO ann_clock VALUES(1,0);
CREATE TABLE IF NOT EXISTS ann_latest(chunk_rowid INTEGER PRIMARY KEY, seq INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS ann_latest_by_seq ON ann_latest(seq);
CREATE TRIGGER IF NOT EXISTS ann_insert AFTER INSERT ON chunks BEGIN
 UPDATE ann_clock SET seq=seq+1 WHERE id=1;
 INSERT OR REPLACE INTO ann_latest VALUES(new.rowid,(SELECT seq FROM ann_clock WHERE id=1)); END;
CREATE TRIGGER IF NOT EXISTS ann_delete AFTER DELETE ON chunks BEGIN
 UPDATE ann_clock SET seq=seq+1 WHERE id=1;
 INSERT OR REPLACE INTO ann_latest VALUES(old.rowid,(SELECT seq FROM ann_clock WHERE id=1)); END;
CREATE TRIGGER IF NOT EXISTS ann_update AFTER UPDATE ON chunks BEGIN
 UPDATE ann_clock SET seq=seq+1 WHERE id=1;
 INSERT OR REPLACE INTO ann_latest VALUES(old.rowid,(SELECT seq FROM ann_clock WHERE id=1));
 INSERT OR REPLACE INTO ann_latest VALUES(new.rowid,(SELECT seq FROM ann_clock WHERE id=1)); END;
''')
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO ann_meta VALUES('identity',?)", (uuid.uuid4().hex,))
        self.database_id = self.db.execute("SELECT value FROM ann_meta WHERE key='identity'").fetchone()[0]

    def build_ann(self, embedding_identity, *, shard_size=100000, dtype='f32',
                  threads=4, progress=None):
        """Stream one consistent projection snapshot; publish manifest last.

        At most shard_size vectors reside in the builder. Failed builds leave
        the previous manifest usable. Change history is deliberately retained:
        other readers can still have an older snapshot open.
        """
        if self.db.in_transaction:
            raise ValueError('ANN publication requires committed data; finish the caller transaction first')
        if type(shard_size) is not int or shard_size <= 0:
            raise ValueError('shard_size must be positive')
        dim = embedding_identity.get('dim')
        if type(dim) is not int or dim <= 0 or dtype not in ('f32', 'f16', 'i8'):
            raise ValueError('explicit dimension and f32/f16/i8 storage required')
        if not self.approximate and dtype != 'f32':
            raise ValueError('native exhaustive search requires original f32 snapshots')
        generation = uuid.uuid4().hex
        directory = self.snapshot_dir / generation
        directory.mkdir()
        manifest = {'format': 1, 'database_id': self.database_id,
                    'embedding_identity': dict(embedding_identity), 'dtype': dtype,
                    'shards': [], 'count': 0, 'generation': generation}
        started = time.perf_counter()
        self.db.execute('SAVEPOINT ann_build')
        try:
            manifest['seq'] = self.db.execute('SELECT seq FROM ann_clock WHERE id=1').fetchone()[0]
            cursor = self.db.execute('SELECT rowid,vector,dim,metadata FROM chunks ORDER BY rowid')
            while True:
                rows = cursor.fetchmany(shard_size)
                if not rows:
                    break
                matrix = self._np.empty((len(rows), dim), dtype='float32')
                keys = self._np.empty(len(rows), dtype='uint64')
                for n, (key, blob, actual_dim, metadata) in enumerate(rows):
                    if key <= 0 or actual_dim != dim or json.loads(metadata).get('_embedding_identity') != embedding_identity:
                        raise ValueError('embedding identity/dimension mismatch; rebuild source projections')
                    vector = self._np.frombuffer(blob, dtype='float32')
                    if len(vector) != dim or not self._np.isfinite(vector).all():
                        raise ValueError('invalid source vector')
                    keys[n], matrix[n] = key, vector
                index = self._Index(ndim=dim, metric='cos', dtype=dtype,
                                    connectivity=16, expansion_add=128,
                                    expansion_search=self.expansion_search)
                index.add(keys, matrix, threads=threads)
                filename = '%05d.usearch' % len(manifest['shards'])
                index.save(str(directory / filename))
                manifest['shards'].append({'file': generation + '/' + filename, 'count': len(rows)})
                manifest['count'] += len(rows)
                if progress:
                    progress({'indexed': manifest['count'], 'seconds': time.perf_counter()-started})
                del rows, matrix, keys, index
            cursor.close()
        finally:
            self.db.execute('RELEASE ann_build')
        manifest['build_seconds'] = time.perf_counter()-started
        temporary = directory / 'manifest.json'
        temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
        # Each publication has its own temp name, so two builders cannot mix bytes.
        os.replace(temporary, self.snapshot_dir / 'manifest.json')
        self._load_manifest()
        return manifest

    def _load_manifest(self):
        path = self.snapshot_dir / 'manifest.json'
        if not path.exists():
            raise AnnIndexNotReady('build_ann must finish before enabling ANN retrieval')
        manifest = json.loads(path.read_text(encoding='utf-8'))
        if manifest.get('database_id') != self.database_id or manifest.get('format') != 1:
            raise AnnIndexNotReady('ANN snapshot belongs to another projection database')
        if self._manifest and self._manifest['generation'] == manifest['generation']:
            return
        indexes = []
        paths = [(self.snapshot_dir / s['file']).resolve() for s in manifest['shards']]
        if any(not p.is_relative_to(self.snapshot_dir.resolve()) for p in paths):
            raise AnnIndexNotReady('invalid ANN shard path')
        self.resident = sum(p.stat().st_size for p in paths) <= self.resident_max_bytes
        for shard in manifest['shards']:
            shard_path = (self.snapshot_dir / shard['file']).resolve()
            if not shard_path.is_relative_to(self.snapshot_dir.resolve()):
                raise AnnIndexNotReady('invalid ANN shard path')
            index = self._Index(ndim=manifest['embedding_identity']['dim'], metric='cos',
                                dtype=manifest['dtype'], expansion_search=self.expansion_search)
            if self.resident:
                index.load(str(shard_path))
            else:
                index.view(str(shard_path))
            # Loaded snapshots may carry the builder's exploration setting.
            # Apply the requested query policy after view(), including restarts.
            index.expansion_search = self.expansion_search
            indexes.append(index)
        self._indexes, self._manifest = indexes, manifest

    @staticmethod
    def _allowed(metadata, acl):
        owner = acl.get('owner') or acl.get('requester')
        if owner and metadata.get('owner') is not None and metadata.get('owner') != owner and metadata.get('visibility') != 'shared':
            return False
        allowed = acl.get('visibility')
        return not allowed or metadata.get('visibility') is None or metadata['visibility'] in allowed

    def _validate_snapshot_search_policy(self):
        if not self.approximate and self._manifest['dtype'] != 'f32':
            raise ValueError('native exhaustive search requires an f32 snapshot; rebuild without quantization')

    def search(self, vector, limit=10, acl_filter=None):
        if type(limit) is not int or limit < 0:
            raise ValueError('search limit must be nonnegative')
        if limit == 0:
            return super().search(vector, limit=0, acl_filter=acl_filter)
        self._load_manifest()
        acl = acl_filter or {}
        identity = self._manifest['embedding_identity']
        self._validate_snapshot_search_policy()
        if acl.get('_embedding_identity', identity) != identity:
            raise ValueError('embedding identity mismatch')
        query = self._np.asarray(vector, dtype='float32')
        if query.ndim != 1 or len(query) != identity['dim'] or not self._np.isfinite(query).all():
            raise ValueError('invalid query vector')
        q64 = query.astype('float64')
        qnorm = float(self._np.linalg.norm(q64))
        if qnorm == 0:
            # A zero query has no ANN direction; preserve exact zero-cosine semantics.
            return super().search(vector, limit=limit, acl_filter=acl_filter)
        self.db.execute('SAVEPOINT ann_search')
        try:
            clock = self.db.execute('SELECT seq FROM ann_clock WHERE id=1').fetchone()[0]
            if clock < self._manifest['seq']:
                raise AnnIndexNotReady('projection clock predates ANN snapshot; rebuild after restoring data')
            # One latest sequence per row avoids scanning repeated hot-row writes.
            dirty = {r[0] for r in self.db.execute(
                'SELECT chunk_rowid FROM ann_latest WHERE seq>? LIMIT ?',
                (self._manifest['seq'], self.max_delta+1))}
            if len(dirty) > self.max_delta:
                raise AnnIndexNotReady('ANN delta limit reached; background snapshot rebuild required')
            window = min(self.max_candidates, max(limit * self.oversample, limit + len(dirty)))
            while True:
                result, exhausted = self._search_window(query, q64, qnorm, vector, identity, acl, dirty, window, limit)
                if len(result) >= limit or exhausted:
                    return result
                if window >= self.max_candidates:
                    raise AnnIndexNotReady('ANN candidate cap reached after filters; increase cap or scope the index')
                window = min(self.max_candidates, window * 2)
        finally:
            self.db.execute('RELEASE ann_search')

    def _search_window(self, query, q64, qnorm, vector, identity, acl, dirty, window, limit):
        def nearest():
            for index in self._indexes:
                matches = index.search(query, count=min(len(index), window), threads=self.search_threads,
                                       exact=not self.approximate)
                for key, distance in zip(matches.keys, matches.distances):
                    key, distance = int(key), float(distance)
                    if key not in dirty and math.isfinite(distance):
                        yield distance, key
        keys = {key for _, key in heapq.nsmallest(window, nearest())} | dirty
        candidates = []
        # Hydrate only the shortlist. Never load all metadata/text/1024D vectors.
        for key in keys:
            row = self.db.execute('SELECT memory_id,revision,chunk_index,text,vector,metadata,projection_hash'
                                  ' FROM chunks WHERE rowid=?', (key,)).fetchone()
            if row is None:
                continue
            meta = json.loads(row[5])
            if meta.get('_embedding_identity') != identity:
                raise ValueError('embedding identity mismatch in changed projection')
            if not self._allowed(meta, acl):
                continue
            source_vector = self._np.frombuffer(row[4], dtype='float32').astype('float64')
            if len(source_vector) != len(query) or not self._np.isfinite(source_vector).all():
                raise ValueError('invalid changed projection vector')
            norm = float(self._np.linalg.norm(source_vector))
            relevance = float(self._np.dot(q64, source_vector) / (qnorm * norm)) if norm else 0.0
            candidates.append((relevance, key,
                {'memory_id': row[0], 'revision': row[1], 'chunk_index': row[2], 'text': row[3],
                 'metadata': meta, 'projection_hash': row[6]}))
        candidates.sort(key=lambda item: (-item[0], item[1]))
        result, seen = [], set()
        for relevance, key, item in candidates:
            if acl.get('_distinct_memories') and item['memory_id'] in seen:
                continue
            item['relevance'] = relevance
            seen.add(item['memory_id'])
            result.append(item)
            if len(result) >= limit:
                break
        # If the global shortlist covers every snapshot row, no refill is possible.
        exhausted = window >= self._manifest['count']
        return result, exhausted

    def close(self):
        self._indexes = []
        super().close()


# Explicit name for the quality-preserving default; old experimental imports work.
NativeHybridSqliteStore = AnnHybridSqliteStore
