import json
import io
import tempfile
import unittest

from moyuan import MemoryService, HumanMessage
from moyuan.mcp_server import MCPServer, MCPError


class MCPServerTests(unittest.TestCase):
    def test_standard_stdio_newlines_survive_bad_messages_and_ignore_notifications(self):
        server = MCPServer(object(), scope='dm', author='alice')
        stream = b'[]\n{broken\n' + b'\n'.join(json.dumps(message).encode() for message in (
            {'jsonrpc': '2.0', 'method': 'notifications/initialized'},
            {'jsonrpc': '2.0', 'method': 'tools/list'},
            {'jsonrpc': '2.0', 'id': '中文', 'method': 'initialize',
             'params': {'protocolVersion': '9999-01-01'}},
            {'jsonrpc': '2.0', 'id': 2, 'method': 'ping'},
        )) + b'\n'
        output = io.BytesIO()
        server.serve_stdio(io.BytesIO(stream), output)
        responses = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(len(responses), 4)
        self.assertEqual(responses[0]['error']['code'], -32600)
        self.assertEqual(responses[1]['error']['code'], -32700)
        self.assertEqual(responses[2]['id'], '中文')
        self.assertEqual(responses[2]['result']['protocolVersion'], '2025-06-18')
        self.assertEqual(responses[3], {'jsonrpc': '2.0', 'id': 2, 'result': {}})

    def test_legacy_header_framing_remains_explicitly_compatible(self):
        server = MCPServer(object(), scope='dm', author='alice')
        data = json.dumps({'jsonrpc': '2.0', 'id': 1, 'method': 'tools/list'}).encode()
        stream = b'Content-Length: ' + str(len(data)).encode() + b'\r\n\r\n' + data
        output = io.BytesIO()
        server.serve_stdio(io.BytesIO(stream), output)
        header, response = output.getvalue().split(b'\r\n\r\n', 1)
        self.assertEqual(int(header.split(b':')[1]), len(response))
        self.assertIn('tools', json.loads(response)['result'])

    def test_invalid_envelopes_and_falsey_arguments_are_rejected(self):
        server = MCPServer(object(), scope='dm', author='alice')
        for request in ([], None, 3, 'text', {}, {'jsonrpc': '2.0', 'id': True, 'method': 'ping'}):
            with self.subTest(request=request):
                self.assertEqual(server.handle(request)['error']['code'], -32600)
        for value in ([], None, False, ''):
            with self.subTest(value=value):
                response = server.handle({'jsonrpc': '2.0', 'id': 1, 'method': 'tools/call',
                                         'params': {'name': 'memory.status', 'arguments': value}})
                self.assertEqual(response['error']['code'], -32602)
                response = server.handle({'jsonrpc': '2.0', 'id': 2, 'method': 'tools/list', 'params': value})
                self.assertEqual(response['error']['code'], -32602)
        self.assertEqual(server.handle({'jsonrpc': '2.0', 'id': 1, 'method': 'missing'})['error']['code'], -32601)

    def test_write_notification_has_no_effect_or_reply(self):
        class Memory:
            def ingest(self, message):
                raise AssertionError('notification must not execute a write tool')
        server = MCPServer(Memory(), scope='dm', author='alice', allow_write=True)
        self.assertIsNone(server.handle({'jsonrpc': '2.0', 'method': 'tools/call',
            'params': {'name': 'memory.remember', 'arguments': {'text': 'write'}}}))

    def test_model_cannot_opt_out_of_proactive_veto_or_spoof_identity(self):
        now = 1794794400.0
        with tempfile.TemporaryDirectory() as root:
            memory = MemoryService(root + '/memory.db', clock=lambda: now)
            try:
                memory.ingest(HumanMessage('fact', 'dm', 'alice', '记住：父亲病情需要下周复查', now - 2))
                memory.ingest(HumanMessage('veto', 'dm', 'alice', '不要主动提父亲病情', now - 1))
                memory.drain()
                server = MCPServer(memory, scope='dm', author='alice')
                self.assertEqual(server.call_tool('memory.recall', {'query': '父亲病情'})['meta']['count'], 0)
                self.assertGreater(memory.context('dm', 'alice', '父亲病情', proactive=False).count, 0)
                for forged in ({'proactive': False}, {'scope': 'elsewhere'}, {'author': 'bob'}):
                    with self.subTest(forged=forged), self.assertRaises(MCPError):
                        server.call_tool('memory.recall', {'query': '父亲病情', **forged})
                schema = next(t for t in server.tool_schema() if t['name'] == 'memory.recall')['inputSchema']
                self.assertNotIn('proactive', schema['properties'])
            finally:
                memory.shutdown()

    def test_identity_is_locked_and_writes_are_opt_in(self):
        with tempfile.TemporaryDirectory() as root:
            memory = MemoryService(root + '/memory.db')
            server = MCPServer(memory, scope='scope-a', author='user-a')
            listing = server.handle({'jsonrpc': '2.0', 'id': 1, 'method': 'tools/list'})
            names = {tool['name'] for tool in listing['result']['tools']}
            self.assertEqual(names, {'memory.recall', 'memory.status'})
            denied = server.handle({'jsonrpc': '2.0', 'id': 2, 'method': 'tools/call',
                                    'params': {'name': 'memory.remember', 'arguments': {'text': 'x'}}})
            self.assertEqual(denied['error']['code'], -32602)

    def test_recall_returns_mcp_content(self):
        with tempfile.TemporaryDirectory() as root:
            memory = MemoryService(root + '/memory.db')
            server = MCPServer(memory, scope='scope-a', author='user-a')
            response = server.handle({'jsonrpc': '2.0', 'id': 1, 'method': 'tools/call',
                                      'params': {'name': 'memory.recall', 'arguments': {'query': 'anything'}}})
            self.assertIn('content', response['result'])
            self.assertFalse(response['result']['isError'])

    def test_write_uses_constructor_identity(self):
        with tempfile.TemporaryDirectory() as root:
            memory = MemoryService(root + '/memory.db')
            server = MCPServer(memory, scope='scope-a', author='user-a', allow_write=True)
            result = server.call_tool('memory.remember', {'text': '我喜欢茶'})
            self.assertFalse(result['isError'])
            with memory.store.engine() as engine:
                owner = engine.db.execute('SELECT owner FROM my_inbox').fetchone()[0]
            from moyuan.contracts import stable_id
            self.assertEqual(owner, stable_id('scope-a', 'user-a'))


if __name__ == '__main__':
    unittest.main()
