import os
import unittest
from unittest.mock import patch

from moyuan.adapters.embedding import EmbeddingError, HuggingFaceEmbedding, build_embedding


class HuggingFaceEmbeddingTests(unittest.TestCase):
    def test_build_selects_huggingface_alias(self):
        with patch.dict(os.environ, {'HF_TOKEN': 'hf-test'}, clear=False):
            client = build_embedding(provider='hf', model='BAAI/bge-m3', dim=3, config={})
        self.assertIsInstance(client, HuggingFaceEmbedding)
        self.assertTrue(client.cache_identity()['provider'].startswith('huggingface'))

    def test_batch_vectors_are_validated_and_token_rows_are_mean_pooled(self):
        client = HuggingFaceEmbedding(api_key='hf-test', model='demo/model', dim=3,
                                      base_url='https://hf.invalid/models')
        payload = [
            [1.0, 0.0, 0.0],
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        ]
        with patch('moyuan.adapters.embedding._post_json', return_value=payload) as post:
            result = client.embed(['a', 'b'])
        self.assertEqual(result, [[1.0, 0.0, 0.0], [0.5, 0.5, 0.0]])
        self.assertEqual(post.call_args.args[0], 'https://hf.invalid/models/demo/model')

    def test_single_feature_extraction_payload_is_normalized(self):
        client = HuggingFaceEmbedding(api_key='hf-test', dim=2)
        with patch('moyuan.adapters.embedding._post_json', return_value=[[1.0, 3.0], [3.0, 1.0]]):
            self.assertEqual(client.embed(['a']), [[2.0, 2.0]])

    def test_missing_token_is_actionable(self):
        with patch.dict(os.environ, {}, clear=True):
            with patch('moyuan.adapters.embedding.read_private_config', return_value={}):
                with self.assertRaisesRegex(EmbeddingError, 'Hugging Face token'):
                    HuggingFaceEmbedding()


if __name__ == '__main__':
    unittest.main()
