import os
import unittest
from unittest.mock import patch

from moyuan import (ColBERTBackend, ColBERTError, HashingTokenEncoder,
                    ColBERTSearcherBackend, ColBERTServiceBackend,
                    TransformersColBERTEncoder, maxsim)


class ColBERTTests(unittest.TestCase):
    def test_maxsim_is_mean_best_token_match(self):
        query = [[1.0, 0.0], [0.0, 1.0]]
        docs = [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]
        self.assertAlmostEqual(maxsim(query, docs), 1.0)
        self.assertEqual(maxsim([], docs), 0.0)
        self.assertEqual(maxsim(query, []), 0.0)

    def test_hashing_backend_is_searchable_and_deletable(self):
        backend = ColBERTBackend(HashingTokenEncoder(dim=32), [
            {'id': 'tea', 'text': 'tea and water', 'metadata': {'kind': 'drink'}},
            {'id': 'coffee', 'text': 'coffee and milk', 'metadata': {'kind': 'drink'}},
        ])
        rows = backend.search('tea', limit=2)
        self.assertEqual(rows[0]['id'], 'tea')
        self.assertEqual(rows[0]['metadata']['kind'], 'drink')
        self.assertTrue(backend.delete('tea'))
        self.assertFalse(backend.delete('tea'))
        self.assertEqual(len(backend), 1)

    def test_batch_upsert_encodes_all_documents(self):
        backend = ColBERTBackend(HashingTokenEncoder(dim=16))
        backend.upsert_many([
            {'id': 'a', 'content': 'alpha'},
            {'memory_id': 'b', 'body': 'beta', 'source': 'memory'},
        ])
        self.assertEqual(len(backend), 2)
        self.assertEqual(backend.search('beta', limit=1)[0]['source'], 'memory')

    def test_batch_upsert_preserves_flat_memory_provenance(self):
        backend = ColBERTBackend(HashingTokenEncoder(dim=16), [
            {'memory_id': 'a', 'text': 'alpha', 'owner': 'alice', 'revision': 3,
             'source_ids': ['original'], 'metadata': {'scope': 'private'}}])
        self.assertEqual(backend.search('alpha')[0]['metadata'], {
            'memory_id': 'a', 'owner': 'alice', 'revision': 3,
            'source_ids': ['original'], 'scope': 'private'})
        with self.assertRaisesRegex(ColBERTError, 'conflicting'):
            backend.upsert_many([{'id': 'b', 'text': 'beta', 'owner': 'alice',
                                  'metadata': {'owner': 'bob'}}])

    def test_transformers_encoder_is_lazy(self):
        encoder = TransformersColBERTEncoder(model_name='local-checkpoint')
        self.assertEqual(encoder.model_name, 'local-checkpoint')
        self.assertIsNone(encoder._checkpoint)
        with patch.object(encoder, '_load', side_effect=AssertionError('must stay lazy')):
            self.assertEqual(encoder.encode_documents([]), [])
            self.assertEqual(encoder.encode_queries([]), [])

    def test_checkpoint_uses_distinct_official_query_document_methods(self):
        class Tensor:
            def __init__(self, values): self.values = values
            def detach(self): return self
            def cpu(self): return self
            def tolist(self): return self.values

        class Checkpoint:
            def __init__(self): self.calls = []
            def queryFromText(self, texts, to_cpu):
                self.calls.append(('query', texts))
                return [Tensor([[1.0, 0.0]]) for _ in texts]
            def docFromText(self, texts, keep_dims, to_cpu):
                self.calls.append(('document', texts))
                # Upstream 0.2.22 has list.cpu() failure with this combination.
                if keep_dims is not False or to_cpu:
                    raise AssertionError('invalid official document invocation')
                return [Tensor([[0.0, 1.0]]) for _ in texts]

        checkpoint = Checkpoint()
        encoder = TransformersColBERTEncoder(checkpoint=checkpoint, batch_size=2)
        self.assertEqual(encoder.encode_queries(['a']), [[[1.0, 0.0]]])
        self.assertEqual(encoder.encode_documents(['a', 'b', 'c']), [[[0.0, 1.0]]] * 3)
        self.assertEqual(checkpoint.calls, [('query', ['a']), ('document', ['a', 'b']),
                                           ('document', ['c'])])

    def test_backend_dispatches_query_and_document_encoding(self):
        class Encoder:
            def encode(self, texts): raise AssertionError('generic path loses Q/D markers')
            def encode_queries(self, texts): return [[[1.0, 0.0]] for _ in texts]
            def encode_documents(self, texts):
                return [[([1.0, 0.0] if text == 'answer' else [0.0, 1.0])] for text in texts]

        backend = ColBERTBackend(Encoder(), [{'id': 'a', 'text': 'answer'}])
        backend.upsert('b', 'unrelated')
        self.assertEqual(backend.search('question', limit=2)[0]['id'], 'a')

    @unittest.skipUnless(os.environ.get('MOYUAN_COLBERT_TEST_CHECKPOINT'),
                         'set MOYUAN_COLBERT_TEST_CHECKPOINT for real model regression')
    def test_real_checkpoint_projection_markers_masking_and_retrieval(self):
        encoder = TransformersColBERTEncoder(os.environ['MOYUAN_COLBERT_TEST_CHECKPOINT'])
        queries = encoder.encode_queries(['late interaction'])
        docs = encoder.encode_documents(['late interaction.', 'graph communities'])
        self.assertEqual((len(queries[0]), len(queries[0][0])), (32, 128))
        self.assertEqual(len(docs[0][0]), 128)
        checkpoint = encoder._checkpoint
        query_ids, _ = checkpoint.query_tokenizer.tensorize(['late interaction'])
        doc_ids, _ = checkpoint.doc_tokenizer.tensorize(['late interaction.'])
        self.assertNotEqual(query_ids[0, 1].item(), doc_ids[0, 1].item())
        # The final period is removed from document vectors by official masking.
        self.assertLess(len(docs[0]), len(doc_ids[0]))
        self.assertEqual(queries[0], checkpoint.queryFromText(['late interaction'])[0].tolist())
        backend = ColBERTBackend(encoder, [
            {'id': 'target', 'text': 'late interaction retrieval'},
            {'id': 'distractor', 'text': 'graph communities'},
        ])
        self.assertEqual(backend.search('late interaction', limit=1)[0]['id'], 'target')

    def test_official_searcher_adapter_normalises_tuple_result(self):
        class FakeSearcher:
            collection = {7: 'The actual indexed passage.', 8: 'Another indexed passage.'}
            def search(self, query, k=10):
                self.query, self.k = query, k
                return ([7, 8], [0, 1], [0.9, 0.4])

        backend = ColBERTSearcherBackend(searcher=FakeSearcher())
        rows = backend.search('query', limit=2)
        self.assertEqual([row['id'] for row in rows], ['7', '8'])
        self.assertAlmostEqual(rows[0]['score'], 0.9)
        self.assertEqual(rows[0]['text'], 'The actual indexed passage.')

    def test_searcher_explicit_collection_hydrates_mapping_hits(self):
        class Searcher:
            def search(self, query, k): return {'hits': [{'pid': '7', 'score': 4.2}]}
        rows = ColBERTSearcherBackend(Searcher(), collection={7: 'Real passage'}).search('q')
        self.assertEqual(rows[0]['text'], 'Real passage')

    def test_searcher_refuses_to_use_id_as_passage(self):
        class Searcher:
            def search(self, query, k): return ([7], [1], [4.2])
        with self.assertRaisesRegex(ColBERTError, 'collection'):
            ColBERTSearcherBackend(Searcher()).search('q')

    def test_searcher_does_not_index_collection_path_string(self):
        class Searcher:
            collection = ['Actual passage']
            def search(self, query, k): return ([0], [1], [4.2])
        rows = ColBERTSearcherBackend(Searcher(), collection='collection.tsv').search('q')
        self.assertEqual(rows[0]['text'], 'Actual passage')

    def test_searcher_rejects_missing_negative_and_malformed_passage_ids(self):
        class Searcher:
            def search(self, query, k): return ([self.pid], [1], [4.2])
        searcher = Searcher()
        backend = ColBERTSearcherBackend(searcher, collection=['Only passage'])
        for pid in (7, -1, 0.5):
            with self.subTest(pid=pid), self.assertRaises(ColBERTError):
                searcher.pid = pid
                backend.search('q')

    def test_searcher_rejects_mismatched_tuple_lengths(self):
        class Searcher:
            collection = ['passage']
            def search(self, query, k): return ([0, 1], [1], [4.2])
        with self.assertRaisesRegex(ColBERTError, 'mismatched'):
            ColBERTSearcherBackend(Searcher()).search('q')

    def test_searcher_accepts_official_excess_ranks_for_small_index(self):
        class Searcher:
            collection = ['passage']
            def search(self, query, k): return ([0], list(range(1, k + 1)), [4.2])
        rows = ColBERTSearcherBackend(Searcher()).search('q', limit=24)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['text'], 'passage')

    def test_service_preserves_provenance_and_rejects_conflicts(self):
        hit = {'pid': 3, 'text': 'passage', 'owner': 'alice', 'revision': 2,
               'metadata': {'scope': 'private'}}
        rows = ColBERTServiceBackend._normalise({'topk': [hit]}, 10)
        self.assertEqual(rows[0]['metadata'], {'scope': 'private', 'owner': 'alice', 'revision': 2})
        hit['metadata']['owner'] = 'bob'
        with self.assertRaisesRegex(ColBERTError, 'conflicting'):
            ColBERTServiceBackend._normalise({'topk': [hit]}, 10)

    def test_searcher_does_not_repeat_request_after_internal_type_error(self):
        class Searcher:
            calls = 0
            def search(self, query, k):
                self.calls += 1
                raise TypeError('failure inside the official searcher')
        searcher = Searcher()
        with self.assertRaises(ColBERTError):
            ColBERTSearcherBackend(searcher).search('q')
        self.assertEqual(searcher.calls, 1)

    def test_official_searcher_requires_index_when_not_injected(self):
        with self.assertRaises(ColBERTError):
            ColBERTSearcherBackend()

    def test_official_searcher_reports_missing_runtime_or_index(self):
        backend = ColBERTSearcherBackend(index='missing-colbert-index')
        with self.assertRaises(ColBERTError):
            backend.search('query', limit=1)

    def test_service_endpoint_rejects_plaintext_remote(self):
        with self.assertRaises(ValueError):
            ColBERTServiceBackend('http://example.com')

    def test_service_payload_normalization_is_explicit(self):
        rows = ColBERTServiceBackend._normalise(
            {'results': [{'pid': 3, 'content': 'doc', 'score': 0.8}]}, 10)
        self.assertEqual(rows[0]['id'], '3')
        self.assertEqual(rows[0]['text'], 'doc')

    @patch('moyuan.adapters.colbert.urllib.request.urlopen')
    def test_service_get_mode_matches_colbert_serve_shape(self, urlopen):
        class Response:
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def read(self): return b'{"query": "who won?", "topk": [{"pid": 1, "rank": 1, "text": "doc", "score": 0.7, "prob": 1.0}]}'
        urlopen.return_value = Response()
        backend = ColBERTServiceBackend('http://127.0.0.1:8893', path='/api/search', method='GET')
        rows = backend.search('who won?', limit=2)
        self.assertEqual(rows[0]['id'], '1')
        self.assertEqual(rows[0]['text'], 'doc')
        self.assertEqual(rows[0]['metadata'], {'rank': 1, 'prob': 1.0})
        request = urlopen.call_args.args[0]
        self.assertEqual(request.method, 'GET')
        self.assertIn('query=who+won%3F', request.full_url)

    def test_service_accepts_known_empty_envelopes(self):
        for key in ('topk', 'results', 'hits', 'data'):
            with self.subTest(key=key):
                self.assertEqual(ColBERTServiceBackend._normalise({key: []}, 10), [])

    def test_service_rejects_unknown_or_broken_shapes(self):
        for body in ({}, {'status': 'ok'}, {'topk': None}, {'topk': {}}, {'topk': ['oops']}):
            with self.subTest(body=body), self.assertRaises(ColBERTError):
                ColBERTServiceBackend._normalise(body, 10)

    def test_service_refuses_missing_passage_and_invalid_score(self):
        for hit in ({'pid': 3, 'score': 0.8}, {'pid': 3, 'text': None},
                    {'pid': 3, 'text': 'passage', 'score': float('nan')},
                    {'pid': 3, 'text': 'passage', 'score': 'invalid'}):
            with self.subTest(hit=hit), self.assertRaises(ColBERTError):
                ColBERTServiceBackend._normalise({'topk': [hit]}, 10)


if __name__ == '__main__':
    unittest.main()
