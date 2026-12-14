"""Small raw-flat native correctness tests; no scale/performance experiment."""
import hashlib
import importlib.util
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adapters.flat_native_store import RawFlatNativeHybridSqliteStore
from adapters.ann_store import AnnHybridSqliteStore, AnnIndexNotReady
from adapters.vector_store import SqliteVectorStore

IDENTITY = {'provider': 'flat-test', 'model': 'two-dimensional', 'version': '1', 'dim': 2}
META = {'_embedding_identity': IDENTITY, 'visibility': 'shared', 'owner': 'reader'}
ACL = {'_embedding_identity': IDENTITY, 'owner': 'reader', 'requester': 'reader', '_distinct_memories': True}


class Tokenizer:
    identity = 'flat-tests-tokenizer-v1'
    def tokens(self, text): return str(text).lower().split()


@unittest.skipUnless(importlib.util.find_spec('usearch') and importlib.util.find_spec('numpy'), 'native dependencies required')
class FlatNativeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='flat-native-tests-')
        self.root = Path(self.tmp.name)
        self.store = RawFlatNativeHybridSqliteStore(self.root / 'index.db', self.root / 'snapshots',
                                                   Tokenizer(), oversample=1, max_delta=32)

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def add(self, mid, vectors, revision=1, metadata=None):
        self.store.upsert(mid, revision, [mid] * len(vectors), vectors,
                          META if metadata is None else metadata, 'hash-' + mid)

    def reopen(self, **kwargs):
        self.store.close()
        self.store = RawFlatNativeHybridSqliteStore(self.root / 'index.db', self.root / 'snapshots',
                                                   Tokenizer(), oversample=1, **kwargs)

    def search(self, query=(1., 0.), limit=2):
        return self.store.search(query, limit, ACL)

    def oracle(self, query=(1., 0.), limit=2):
        return SqliteVectorStore.search(self.store, query, limit, ACL)

    def compare(self, query=(1., 0.), limit=2):
        got, expected = self.search(query, limit), self.oracle(query, limit)
        self.assertEqual([(r['memory_id'], r['revision']) for r in got],
                         [(r['memory_id'], r['revision']) for r in expected])
        for left, right in zip(got, expected):
            self.assertAlmostEqual(left['relevance'], right['relevance'], places=7)
        return got

    def manifest(self):
        return json.loads((self.root / 'snapshots' / 'manifest.json').read_text(encoding='utf-8'))

    def write_manifest(self, value):
        (self.root / 'snapshots' / 'manifest.json').write_text(json.dumps(value), encoding='utf-8')

    def test_module_exact_api_shape_relative_positions_and_readonly_map(self):
        import numpy as np
        from usearch.index import search, Matches, BatchMatches, Index
        file = self.root / 'api.f32'
        np.array([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]], dtype='float32').tofile(file)
        matrix = np.memmap(file, dtype='float32', shape=(4, 2), mode='r')
        try:
            with patch.object(Index, 'add', side_effect=AssertionError('HNSW must not be built')):
                single = search(matrix, np.array([0., 1.], dtype='float32'), 2, metric='cos', exact=True, threads=1)
                one_row = search(matrix, np.array([[0., 1.]], dtype='float32'), 2, metric='cos', exact=True, threads=1)
                batch = search(matrix, np.array([[0., 1.], [-1., 0.]], dtype='float32'), 2,
                               metric='cos', exact=True, threads=1)
            self.assertIsInstance(single, Matches)
            self.assertIsInstance(one_row, Matches)
            self.assertIsInstance(batch, BatchMatches)
            self.assertEqual(int(single.keys[0]), 1)
            self.assertEqual(int(batch[1].keys[0]), 2)
            self.assertEqual(single.keys.ndim, 1)
            self.assertEqual(single.keys.dtype, np.dtype('uint64'))
            self.assertEqual(single.distances.dtype, np.dtype('float32'))
            self.assertTrue(matrix.flags.c_contiguous)
            self.assertFalse(matrix.flags.writeable)
        finally:
            matrix._mmap.close()

    def test_inherits_search_delta_acl_and_keeps_default_budget(self):
        self.assertIs(RawFlatNativeHybridSqliteStore.search, AnnHybridSqliteStore.search)
        self.assertIs(RawFlatNativeHybridSqliteStore._search_window, AnnHybridSqliteStore._search_window)
        self.assertEqual(self.store.resident_max_bytes, 512 * 1024**2)
        self.assertFalse(self.store.approximate)
        with self.assertRaises(ValueError): self.store.build_ann(IDENTITY)
        with self.assertRaises(ValueError):
            RawFlatNativeHybridSqliteStore(self.root / 'unused.db', self.root / 'unused', Tokenizer(), approximate=True)

    def test_noncontiguous_rowids_are_mapped_and_no_hnsw_is_constructed(self):
        from usearch.index import Index
        self.add('a', [[0., 1.]])
        self.add('b', [[1., 0.]])
        self.store.db.execute("UPDATE chunks SET rowid=11 WHERE memory_id='a'")
        self.store.db.execute("UPDATE chunks SET rowid=29 WHERE memory_id='b'")
        self.store.db.commit()
        with patch.object(Index, 'add', side_effect=AssertionError('HNSW construction')):
            manifest = self.store.build_flat(IDENTITY, batch_size=1)
            result = self.compare(limit=2)
        self.assertEqual(result[0]['memory_id'], 'b')
        self.assertEqual(manifest['format'], self.store.FORMAT)
        data = (self.root / 'snapshots' / manifest['rowids']).read_bytes()
        self.assertEqual(struct.unpack('<qq', data), (11, 29))

    def test_resident_and_mmap_reopen_match_oracle_and_do_not_copy_matrix_per_query(self):
        self.add('a', [[1., 0.]])
        self.add('b', [[.8, .6]])
        self.add('c', [[0., 1.]])
        self.store.build_flat(IDENTITY)
        for budget, resident in ((0, False), (8 * 1024**3, True)):
            self.reopen(resident_max_bytes=budget)
            self.store._load_manifest()
            self.assertIs(self.store.resident, resident)
            shard = self.store._indexes[0]
            original, seen = shard.native_search, []
            def spy(dataset, *args, **kwargs):
                seen.append((id(dataset), dataset.__array_interface__['data'][0]))
                self.assertIs(dataset, shard.matrix)
                return original(dataset, *args, **kwargs)
            shard.native_search = spy
            self.compare(limit=2)
            self.compare(query=(.1, 1.), limit=2)
            self.assertGreaterEqual(len(seen), 2)
            self.assertEqual(len(set(seen)), 1)

    def test_multichunk_and_acl_force_refill_before_distinct_topk(self):
        self.add('private', [[1., 0.]], metadata=dict(META, visibility='private', owner='other'))
        self.add('many', [[.99, .01]] * 6)
        self.add('next', [[.8, .6]])
        self.add('last', [[0., 1.]])
        self.store.build_flat(IDENTITY)
        shard, calls = self.store._indexes[0], []
        original = shard.native_search
        def spy(dataset, query, *args, **kwargs):
            calls.append(kwargs['count'])
            return original(dataset, query, *args, **kwargs)
        shard.native_search = spy
        result = self.compare(limit=2)
        self.assertEqual([r['memory_id'] for r in result], ['many', 'next'])
        self.assertGreater(len(calls), 1)

    def test_old_writer_add_update_delete_and_rowid_reuse_remain_visible(self):
        self.add('a', [[1., 0.]])
        self.add('b', [[0., 1.]])
        self.store.build_flat(IDENTITY)
        writer = SqliteVectorStore(self.store.path)
        try:
            writer.upsert('a', 2, ['a-new'], [[-1., 0.]], META, 'hash-a-new')
            writer.upsert('c', 1, ['c'], [[.9, .1]], META, 'hash-c')
            writer.delete('b')
            self.compare(limit=3)
            rowid = writer.db.execute("SELECT rowid FROM chunks WHERE memory_id='a'").fetchone()[0]
            writer.delete('a')
            writer.upsert('reuse', 1, ['reuse'], [[1., 0.]], META, 'hash-reuse')
            writer.db.execute("UPDATE chunks SET rowid=? WHERE memory_id='reuse'", (rowid,))
            writer.db.commit()
            result = self.compare(limit=2)
            self.assertEqual(result[0]['memory_id'], 'reuse')
            self.assertNotIn('a', [r['memory_id'] for r in result])
        finally:
            writer.close()

    def test_build_snapshot_excludes_concurrent_writer_and_delta_includes_it(self):
        self.add('a', [[1., 0.]])
        self.add('b', [[0., 1.]])
        writer = SqliteVectorStore(self.store.path)
        called = []
        def progress(info):
            if not called:
                called.append(True)
                writer.upsert('new', 1, ['new'], [[.9, .1]], META, 'hash-new')
        try:
            manifest = self.store.build_flat(IDENTITY, batch_size=1, progress=progress)
            self.assertEqual(manifest['count'], 2)
            self.assertEqual(self.store.total(), 3)
            self.assertEqual(len(self.compare(limit=3)), 3)
        finally:
            writer.close()

    def test_failed_build_preserves_published_generation(self):
        self.add('a', [[1., 0.]])
        original = self.store.build_flat(IDENTITY)
        def broken(info): raise RuntimeError('observer interrupted')
        with self.assertRaises(RuntimeError): self.store.build_flat(IDENTITY, progress=broken)
        self.assertEqual(self.manifest(), original)
        self.assertFalse(self.store.db.in_transaction)
        self.assertEqual(self.compare(limit=1)[0]['memory_id'], 'a')

    def test_payload_allocation_failure_preserves_public_and_active_generation(self):
        self.add('a', [[1., 0.]])
        original = self.store.build_flat(IDENTITY)
        previous = self.store._indexes[0]
        published = (self.root / 'snapshots' / 'manifest.json').read_bytes()
        self.add('new', [[0., 1.]])
        fromfile = self.store._np.fromfile
        for fail_on in (1, 2):
            with self.subTest(fail_on=fail_on):
                calls = []
                def fail(*args, **kwargs):
                    calls.append(True)
                    if len(calls) == fail_on:
                        raise MemoryError('injected allocation failure')
                    return fromfile(*args, **kwargs)
                with patch.object(self.store._np, 'fromfile', side_effect=fail):
                    with self.assertRaises(MemoryError): self.store.build_flat(IDENTITY)
                    self.assertEqual((self.root / 'snapshots' / 'manifest.json').read_bytes(), published)
                    self.assertEqual(self.store._manifest, original)
                    self.assertIs(self.store._indexes[0], previous)
                    # Old snapshot plus its inherited delta remains queryable
                    # even while new payload allocation is still failing.
                    self.assertEqual(len(self.compare(limit=2)), 2)

    def test_partial_mmap_preparation_failure_releases_only_new_resources(self):
        self.add('a', [[1., 0.]])
        self.store.resident_max_bytes = 0
        original = self.store.build_flat(IDENTITY)
        previous = self.store._indexes[0]
        memmap, created = self.store._np.memmap, []
        def fail(*args, **kwargs):
            if created:
                raise MemoryError('second mmap preparation failed')
            data = memmap(*args, **kwargs)
            created.append(data)
            return data
        with patch.object(self.store._np, 'memmap', side_effect=fail):
            with self.assertRaises(MemoryError): self.store.build_flat(IDENTITY)
        self.assertTrue(created[0]._mmap.closed)
        self.assertFalse(previous.matrix._mmap.closed)
        self.assertFalse(previous.rowids._mmap.closed)
        self.assertEqual(self.manifest(), original)
        self.assertIs(self.store._indexes[0], previous)
        self.compare(limit=1)

    def test_publication_failure_releases_prepared_maps_and_keeps_old_generation(self):
        self.add('a', [[1., 0.]])
        self.store.resident_max_bytes = 0
        original = self.store.build_flat(IDENTITY)
        previous, prepared = self.store._indexes[0], []
        prepare = self.store._prepare_manifest
        def observe(manifest):
            result = prepare(manifest)
            prepared.append(result)
            return result
        with patch.object(self.store, '_prepare_manifest', side_effect=observe), \
                patch('adapters.flat_native_store.os.replace', side_effect=OSError('publication failed')):
            with self.assertRaises(OSError): self.store.build_flat(IDENTITY)
        self.assertEqual(self.manifest(), original)
        self.assertIs(self.store._indexes[0], previous)
        self.assertTrue(prepared[0][0][0].matrix._mmap.closed)
        self.assertTrue(prepared[0][0][0].rowids._mmap.closed)
        self.assertFalse(previous.matrix._mmap.closed)
        self.compare(limit=1)

    def test_failed_publication_does_not_roll_back_a_concurrent_publish(self):
        import os
        self.add('a', [[1., 0.]])
        original = self.store.build_flat(IDENTITY)
        other = RawFlatNativeHybridSqliteStore(self.root / 'index.db', self.root / 'snapshots', Tokenizer())
        replace, competing = os.replace, []
        entering = []
        def race(src, dst):
            if entering:
                return replace(src, dst)
            entering.append(True)
            competing.append(other.build_flat(IDENTITY))
            raise OSError('this publisher failed after another publisher committed')
        try:
            with patch('adapters.flat_native_store.os.replace', side_effect=race):
                with self.assertRaises(OSError): self.store.build_flat(IDENTITY)
            self.assertEqual(self.manifest(), competing[0])
            self.assertNotEqual(competing[0]['generation'], original['generation'])
            self.assertEqual(self.store._manifest, original)
            self.compare(limit=1)
            self.assertEqual(self.store._manifest, competing[0])
        finally:
            other.close()

    def test_uncommitted_source_and_invalid_source_are_rejected(self):
        self.add('a', [[1., 0.]])
        self.store.db.execute('BEGIN')
        with self.assertRaises(ValueError): self.store.build_flat(IDENTITY)
        self.assertTrue(self.store.db.in_transaction)
        self.store.db.rollback()
        self.store.db.execute("UPDATE chunks SET metadata='{}'")
        self.store.db.commit()
        with self.assertRaises(ValueError): self.store.build_flat(IDENTITY)
        self.assertFalse((self.root / 'snapshots' / 'manifest.json').exists())

    def test_out_of_domain_build_preserves_published_and_active_generation(self):
        self.add('a', [[1., 0.]])
        original = self.store.build_flat(IDENTITY)
        previous = self.store._indexes[0]
        for magnitude in (1e-30, 1e20, 1e-7, 1e7):
            with self.subTest(magnitude=magnitude):
                self.add('outside', [[magnitude, 0.]])
                with self.assertRaisesRegex(ValueError, 'source L2 norm'):
                    self.store.build_flat(IDENTITY)
                self.assertEqual(self.manifest(), original)
                self.assertIs(self.store._indexes[0], previous)
                self.assertFalse(self.store.db.in_transaction)
                # Unpublished dirty rows use inherited f64 evaluation, not the
                # native matrix; the old generation remains usable.
                self.compare(limit=2)

    def test_supported_source_magnitudes_preserve_bytes_and_zero_ranks_above_negative(self):
        for mid, vector in (('small', [1e-5, 0.]), ('large', [0., 1e5]),
                            ('zero', [0., 0.]), ('negative', [-1., 0.])):
            self.add(mid, [vector])
        source = b''.join(row[0] for row in self.store.db.execute('SELECT vector FROM chunks ORDER BY rowid'))
        manifest = self.store.build_flat(IDENTITY)
        self.assertEqual((self.root / 'snapshots' / manifest['vectors']).read_bytes(), source)
        self.assertEqual(manifest['vectors_sha256'], hashlib.sha256(source).hexdigest())
        self.compare(limit=4)
        self.store.delete('small')
        self.store.delete('large')
        self.store.build_flat(IDENTITY)
        self.assertEqual(self.compare(limit=1)[0]['memory_id'], 'zero')
        self.compare(query=(0., 0.), limit=2)

    def test_native_query_normalization_preserves_authoritative_scores(self):
        import numpy as np
        self.add('best', [[1., .2]])
        self.add('decoy', [[.8, .6]])
        self.add('negative', [[-1., 0.]])
        self.store.build_flat(IDENTITY)
        shard, observed = self.store._indexes[0], []
        native = shard.native_search
        def spy(matrix, query, **kwargs):
            self.assertIs(matrix, shard.matrix)
            observed.append(query.copy())
            self.assertEqual(query.dtype, np.dtype('float32'))
            self.assertAlmostEqual(float(np.linalg.norm(query.astype('float64'))), 1., places=6)
            return native(matrix, query, **kwargs)
        shard.native_search = spy
        for magnitude in (1e-30, 1e20, 1e-6, 1e6):
            with self.subTest(magnitude=magnitude):
                self.assertEqual(self.compare(query=(magnitude, .2*magnitude), limit=1)[0]['memory_id'], 'best')
        self.assertEqual(len(observed), 4)
        for query in ([float('inf'), 0.], [float('nan'), 0.], [0., 0.]):
            with self.assertRaisesRegex(ValueError, 'query'):
                shard.search(query, count=1)

    def test_f32_near_tie_shortlist_is_not_a_strict_f64_topk_contract(self):
        for i in range(5):
            self.add('decoy-' + str(i), [[1., 1e-4]])
        self.add('best', [[1., 0.]])
        self.store.oversample = 4
        self.store.build_flat(IDENTITY)
        got, gold = self.search(limit=1), self.oracle(limit=1)
        self.assertEqual(gold[0]['memory_id'], 'best')
        # Native f32 may collapse these angles to a tie. Require bounded score
        # error, not identical IDs. A future native kernel may resolve the tie.
        self.assertLessEqual(abs(got[0]['relevance'] - gold[0]['relevance']), 1e-8)
        self.store.oversample = 6
        self.assertEqual(self.compare(limit=1)[0]['memory_id'], 'best')

    def test_invalid_manifest_uuid_format_path_count_dtype_and_seq_rejected(self):
        self.add('a', [[1., 0.]])
        original = self.store.build_flat(IDENTITY)
        changes = ({'database_id': 'other'}, {'format': 1}, {'vectors': '../outside'},
                   {'count': 2}, {'dtype': 'f16'}, {'rowid_dtype': 'u64'}, {'seq': -1},
                   {'seq': original['seq'] + 999}, {'embedding_identity': dict(IDENTITY, dim=3)})
        for change in changes:
            with self.subTest(change=change):
                self.reopen()
                self.write_manifest(dict(original, **change))
                with self.assertRaises((ValueError, AnnIndexNotReady)): self.search(limit=1)
                self.write_manifest(original)

    def test_corrupt_payload_and_resigned_nonfinite_or_nonpositive_key_rejected(self):
        import numpy as np
        self.add('a', [[1., 0.]])
        original = self.store.build_flat(IDENTITY)
        vector_path = self.root / 'snapshots' / original['vectors']
        key_path = self.root / 'snapshots' / original['rowids']
        for field, path, payload, resign in (
                ('vectors', vector_path, b'x', False),
                ('vectors', vector_path, np.array([float('nan'), 0], dtype='<f4').tobytes(), True),
                ('vectors', vector_path, np.array([1e-30, 0], dtype='<f4').tobytes(), True),
                ('vectors', vector_path, np.array([1e20, 0], dtype='<f4').tobytes(), True),
                ('rowids', key_path, struct.pack('<q', 0), True)):
            with self.subTest(field=field, resign=resign):
                saved = path.read_bytes()
                self.reopen()
                path.write_bytes(payload)
                manifest = dict(original)
                if resign: manifest[field + '_sha256'] = hashlib.sha256(payload).hexdigest()
                self.write_manifest(manifest)
                with self.assertRaises(AnnIndexNotReady): self.search(limit=1)
                path.write_bytes(saved)
                self.write_manifest(original)

    def test_delta_limit_identity_and_candidate_cap_still_fail_closed(self):
        self.add('private', [[1., 0.]], metadata=dict(META, visibility='private', owner='other'))
        self.add('public', [[0., 1.]])
        self.store.build_flat(IDENTITY)
        self.store.max_candidates = 1
        with self.assertRaises(AnnIndexNotReady): self.search(limit=1)
        self.store.max_candidates = 65536
        with self.assertRaises(ValueError): self.store.search([1., 0.], 1, dict(ACL, _embedding_identity=dict(IDENTITY, version='2')))
        self.store.max_delta = 0
        self.add('new', [[.8, .2]])
        with self.assertRaises(AnnIndexNotReady): self.search(limit=1)

    def test_zero_query_empty_snapshot_and_source_immutability(self):
        empty = self.store.build_flat(IDENTITY)
        self.assertEqual(empty['count'], 0)
        self.assertEqual(self.search(), [])
        self.add('a', [[1., 0.]])
        self.add('b', [[0., 1.]])
        before = self.store.db.execute('SELECT * FROM chunks ORDER BY rowid').fetchall()
        self.store.build_flat(IDENTITY)
        self.compare(query=(0., 0.), limit=2)
        self.compare(query=(1., 0.), limit=2)
        self.assertEqual(self.store.db.execute('SELECT * FROM chunks ORDER BY rowid').fetchall(), before)


if __name__ == '__main__':
    unittest.main(verbosity=2)
