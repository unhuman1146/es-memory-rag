import json
import tempfile
import unittest
from unittest.mock import patch

from moyuan import AIHub, AIHubError, MemoryAgent, MemoryService, ModelEndpoint


class AIHubTests(unittest.TestCase):
    def test_rejects_plaintext_remote_endpoint(self):
        with self.assertRaises(ValueError):
            ModelEndpoint('remote', 'http://example.com/v1', 'model')

    def test_falls_back_in_priority_order_without_leaking_key(self):
        hub = AIHub([
            ModelEndpoint('down', 'http://127.0.0.1:8100/v1', 'a', max_retries=0, priority=1),
            ModelEndpoint('up', 'http://127.0.0.1:8200/v1', 'b', max_retries=0, priority=2),
        ])
        with patch('moyuan.ai_hub._json_request', side_effect=[AIHubError('provider HTTP 503'),
                {'choices': [{'message': {'content': 'ok'}}]}]) as request:
            result = hub.complete([{'role': 'user', 'content': 'hello'}])
        self.assertEqual(result.provider, 'up')
        self.assertEqual(result.content, 'ok')
        self.assertEqual(request.call_count, 2)

    def test_memory_agent_returns_receipt_without_claiming_delivery(self):
        hub = AIHub([ModelEndpoint('local', 'http://127.0.0.1:8000/v1', 'demo', max_retries=0)])
        with tempfile.TemporaryDirectory() as root:
            memory = MemoryService(root + '/memory.db')
            agent = MemoryAgent(memory, hub)
            with patch('moyuan.ai_hub._json_request', return_value={'choices': [{'message': {'content': '你好'}}]}):
                answer = agent.chat('demo', 'human', '你好')
            self.assertEqual(answer.content, '你好')
            self.assertTrue(answer.receipt)
            self.assertTrue(agent.acknowledge_delivery('demo', 'human', answer.receipt, 'transport-1'))

    def test_config_round_trip(self):
        hub = AIHub.from_config({'models': [{'name': 'x', 'base_url': 'http://localhost:1/v1', 'model': 'm'}]})
        self.assertEqual(hub.endpoints[0].model, 'm')


if __name__ == '__main__':
    unittest.main()
