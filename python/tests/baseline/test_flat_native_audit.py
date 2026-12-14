"""Independent, small RawFlat boundary checks. All scratch data stays on E:."""
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adapters.flat_native_store import RawFlatNativeHybridSqliteStore
from adapters.ann_store import AnnIndexNotReady
from adapters.vector_store import SqliteVectorStore

IDENTITY = dict(provider='audit', model='small', version='1', dim=2)
META = dict(_embedding_identity=IDENTITY, owner='alice', visibility='shared')
ACL = dict(_embedding_identity=IDENTITY, owner='alice', _distinct_memories=True)


class Tokenizer:
    identity = 'independent-flat-audit'
    def tokens(self, text):
        return str(text).split()


class FlatAuditTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='raw-flat-audit-', dir=tempfile.gettempdir())
        self.root = Path(self.tmp.name)
        self.store = self.open_store()

    def open_store(self, **kwargs):
        return RawFlatNativeHybridSqliteStore(self.root / 'index.db', self.root / 'snapshots',
                                             Tokenizer(), oversample=1, **kwargs)

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def add(self, mid, vector, metadata=None):
        self.store.upsert(mid, 1, [mid], [vector], metadata or META, 'hash-' + mid)

    def check_oracle(self, query=(1., 0.), limit=10):
        actual = self.store.search(query, limit, ACL)
        expected = SqliteVectorStore.search(self.store, query, limit, ACL)
        self.assertEqual([(x['memory_id'], x['revision'], x['chunk_index']) for x in actual],
                         [(x['memory_id'], x['revision'], x['chunk_index']) for x in expected])
        for a, b in zip(actual, expected):
            self.assertAlmostEqual(a['relevance'], b['relevance'], places=7)
        return actual

    def test_large_signed_sqlite_keys_and_reused_key_have_no_float_roundtrip(self):
        self.add('small', [0., 1.])
        self.add('huge', [1., 0.])
        self.add('largest', [-1., 0.])
        keys = [17, 2**53 + 11, 2**63 - 1]
        for mid, key in zip(['small', 'huge', 'largest'], keys):
            self.store.db.execute('UPDATE chunks SET rowid=? WHERE memory_id=?', (key, mid))
        self.store.db.commit()
        manifest = self.store.build_flat(IDENTITY)
        self.assertEqual(struct.unpack('<qqq', (self.root / 'snapshots' / manifest['rowids']).read_bytes()), tuple(keys))
        self.assertEqual(self.check_oracle(limit=1)[0]['memory_id'], 'huge')
        self.store.db.execute("DELETE FROM chunks WHERE memory_id='huge'")
        self.store.db.execute("UPDATE chunks SET rowid=?, vector=? WHERE memory_id='largest'",
                              (keys[1], struct.pack('<ff', .8, .2)))
        self.store.db.commit()
        self.assertEqual(self.check_oracle(limit=2)[0]['memory_id'], 'largest')

    def test_empty_and_zero_vectors_negative_scores_and_empty_delta(self):
        self.store.build_flat(IDENTITY)
        self.assertEqual(self.check_oracle(), [])
        self.add('zero', [0., 0.])
        self.add('negative', [-1., 0.])
        self.add('positive', [1., 0.])
        self.check_oracle()  # All rows are the delta over an empty snapshot.
        self.store.build_flat(IDENTITY)
        self.assertEqual([x['memory_id'] for x in self.check_oracle()], ['positive', 'zero', 'negative'])
        self.check_oracle(query=(0., 0.))

    def test_zero_source_outranks_negative_when_native_shortlist_is_one(self):
        for i in range(5):
            self.add('negative-' + str(i), [-1., 0.])
        self.add('zero', [0., 0.])
        self.store.build_flat(IDENTITY)
        self.assertEqual(self.check_oracle(limit=1)[0]['memory_id'], 'zero')

    def test_extreme_finite_query_magnitudes_keep_regular_source_top1(self):
        self.store.oversample = 4
        for i in range(5):
            self.add('decoy-' + str(i), [.8, .6])
        self.add('best', [1., 0.])
        self.store.build_flat(IDENTITY)
        for magnitude in (1e-30, 1e20):
            with self.subTest(magnitude=magnitude):
                self.assertEqual(self.check_oracle(query=(magnitude, 0.), limit=1)[0]['memory_id'], 'best')

    def test_out_of_supported_source_norm_domain_rejects_build_without_publication(self):
        self.add('regular', [1., 0.])
        old = self.store.build_flat(IDENTITY)
        for magnitude in (1e-30, 1e20):
            with self.subTest(magnitude=magnitude):
                self.add('out-of-domain', [magnitude, 0.])
                with self.assertRaises(ValueError):
                    self.store.build_flat(IDENTITY)
                manifest = json.loads((self.root / 'snapshots' / 'manifest.json').read_text(encoding='utf-8'))
                self.assertEqual(manifest, old)
                # Changed rows are fully rescored in f64 rather than shortlisted.
                self.check_oracle(limit=2)

    def test_first_load_rejects_out_of_domain_even_with_matching_payload_checksum(self):
        self.add('regular', [1., 0.])
        manifest = self.store.build_flat(IDENTITY)
        self.store.close()
        payload = struct.pack('<ff', 1e20, 0.)
        (self.root / 'snapshots' / manifest['vectors']).write_bytes(payload)
        manifest['vectors_sha256'] = hashlib.sha256(payload).hexdigest()
        (self.root / 'snapshots' / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
        self.store = self.open_store()
        with self.assertRaisesRegex(AnnIndexNotReady, 'norm'):
            self.store.search([1., 0.], 1, ACL)

    def test_exact_resident_threshold_counts_both_payloads(self):
        self.add('one', [1., 0.])
        self.store.build_flat(IDENTITY)
        for budget, resident in [(15, False), (16, True)]:
            self.store.close()
            self.store = self.open_store(resident_max_bytes=budget)
            self.check_oracle(limit=1)
            self.assertEqual(self.store.resident, resident)

    def test_native_extension_receives_same_matrix_without_python_dataset_copy(self):
        import usearch.index as native
        self.add('a', [1., 0.])
        self.add('b', [0., 1.])
        self.store.build_flat(IDENTITY)
        for budget in [0, 1024]:
            self.store.close()
            self.store = self.open_store(resident_max_bytes=budget)
            self.store._load_manifest()
            matrix = self.store._indexes[0].matrix
            compiled, seen = native._exact_search, []
            def wrapped(dataset, *args, **kwargs):
                self.assertIs(dataset, matrix)
                self.assertEqual(dataset.__array_interface__['data'][0], matrix.__array_interface__['data'][0])
                seen.append(True)
                return compiled(dataset, *args, **kwargs)
            with patch.object(native, '_exact_search', side_effect=wrapped):
                self.check_oracle(limit=1)
                self.check_oracle(query=(0., 1.), limit=1)
            self.assertEqual(len(seen), 2)

    def test_failed_atomic_replace_preserves_old_publication_and_reader(self):
        self.add('a', [1., 0.])
        old = self.store.build_flat(IDENTITY)
        with patch('adapters.flat_native_store.os.replace', side_effect=OSError('injected replace failure')):
            with self.assertRaises(OSError):
                self.store.build_flat(IDENTITY)
        manifest = json.loads((self.root / 'snapshots' / 'manifest.json').read_text(encoding='utf-8'))
        self.assertEqual(manifest, old)
        self.assertFalse(self.store.db.in_transaction)
        self.check_oracle(limit=1)

    def test_failed_new_generation_allocation_preserves_old_publication_and_reader(self):
        self.add('a', [1., 0.])
        old = self.store.build_flat(IDENTITY)
        old_shard = self.store._indexes[0]
        with patch.object(self.store._np, 'fromfile', side_effect=MemoryError('injected new generation allocation failure')):
            with self.assertRaises(MemoryError):
                self.store.build_flat(IDENTITY)
        manifest = json.loads((self.root / 'snapshots' / 'manifest.json').read_text(encoding='utf-8'))
        self.assertEqual(manifest, old)
        self.assertEqual(self.store._manifest, old)
        self.assertIs(self.store._indexes[0], old_shard)
        self.check_oracle(limit=1)

    def test_failed_publisher_does_not_undo_another_builders_publication(self):
        import os
        self.add('a', [1., 0.])
        old = self.store.build_flat(IDENTITY)
        other = self.open_store()
        original_replace, published, nested = os.replace, [], []
        def another_builder_wins(source, target):
            if nested:
                return original_replace(source, target)
            nested.append(True)
            other.upsert('b', 1, ['b'], [[0., 1.]], META, 'hash-b')
            published.append(other.build_flat(IDENTITY))
            raise OSError('first publisher fails after the other publisher succeeds')
        try:
            with patch('adapters.flat_native_store.os.replace', side_effect=another_builder_wins):
                with self.assertRaises(OSError):
                    self.store.build_flat(IDENTITY)
            self.assertEqual(self.store._manifest, old)
            manifest = json.loads((self.root / 'snapshots' / 'manifest.json').read_text(encoding='utf-8'))
            self.assertEqual(manifest, published[0])
            self.assertEqual(len(self.check_oracle(limit=2)), 2)
        finally:
            other.close()

    def test_partial_mmap_prepare_failure_releases_only_new_resources(self):
        self.store.close()
        self.store = self.open_store(resident_max_bytes=0)
        self.add('a', [1., 0.])
        old = self.store.build_flat(IDENTITY)
        old_matrix = self.store._indexes[0].matrix
        mapping, opened = self.store._np.memmap, []
        def fail_second_mapping(*args, **kwargs):
            if opened:
                raise OSError('injected rowid mapping failure')
            result = mapping(*args, **kwargs)
            opened.append(result)
            return result
        with patch.object(self.store._np, 'memmap', side_effect=fail_second_mapping):
            with self.assertRaises(OSError):
                self.store.build_flat(IDENTITY)
        self.assertEqual(len(opened), 1)
        self.assertTrue(opened[0]._mmap.closed)
        self.assertFalse(old_matrix._mmap.closed)
        self.assertEqual(json.loads((self.root / 'snapshots' / 'manifest.json').read_text(encoding='utf-8')), old)
        self.check_oracle(limit=1)

    def test_search_uses_one_sqlite_snapshot_and_next_search_sees_acl_revocation(self):
        self.add('public-at-start', [1., 0.])
        self.add('fallback', [0., 1.])
        self.store.build_flat(IDENTITY)
        writer = SqliteVectorStore(self.store.path)
        shard = self.store._indexes[0]
        original, calls = shard.native_search, []
        def revoke_after_read_snapshot(*args, **kwargs):
            if not calls:
                calls.append(True)
                with writer.db:
                    writer.db.execute('UPDATE chunks SET metadata=? WHERE memory_id=?',
                                      (json.dumps(dict(META, visibility='private', owner='bob')), 'public-at-start'))
            return original(*args, **kwargs)
        shard.native_search = revoke_after_read_snapshot
        try:
            first = self.store.search([1., 0.], 1, ACL)
            self.assertEqual(first[0]['memory_id'], 'public-at-start')
            self.assertEqual(self.check_oracle(limit=1)[0]['memory_id'], 'fallback')
        finally:
            writer.close()

    def test_distinct_database_uuid_rejects_shared_snapshot(self):
        self.add('a', [1., 0.])
        self.store.build_flat(IDENTITY)
        other = RawFlatNativeHybridSqliteStore(self.root / 'different.db', self.root / 'snapshots', Tokenizer())
        try:
            self.assertNotEqual(other.database_id, self.store.database_id)
            with self.assertRaises(AnnIndexNotReady):
                other.search([1., 0.], 1, ACL)
        finally:
            other.close()

    def test_dirty_embedding_identity_mismatch_fails_closed(self):
        self.add('a', [1., 0.])
        self.store.build_flat(IDENTITY)
        with self.store.db:
            self.store.db.execute('UPDATE chunks SET metadata=?',
                                  (json.dumps(dict(META, _embedding_identity=dict(IDENTITY, version='2'))),))
        with self.assertRaises(ValueError):
            self.store.search([1., 0.], 1, ACL)

    def test_invalid_native_positions_rejected_before_sqlite_hydration(self):
        import numpy as np
        self.add('a', [1., 0.])
        self.store.build_flat(IDENTITY)
        shard = self.store._indexes[0]
        for keys in [np.array([-1]), np.array([1]), np.array([0.5]), np.array([[0]])]:
            with self.subTest(keys=keys.tolist()):
                shard.native_search = lambda *args, **kwargs: SimpleNamespace(keys=keys, distances=[0.])
                with self.assertRaises(ValueError):
                    self.store.search([1., 0.], 1, ACL)


if __name__ == '__main__':
    unittest.main(verbosity=2)
