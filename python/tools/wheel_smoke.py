"""Run with a clean wheel-only interpreter: python -I tools/wheel_smoke.py OUTPUT."""
import importlib.resources
import json
from pathlib import Path
import sys
import subprocess
import tempfile
import time

import moyuan
from moyuan.configuration import configured_service


def main():
    package = Path(moyuan.__file__).resolve()
    assert 'site-packages' in package.parts, package
    resources = importlib.resources.files('moyuan')
    required = ('NOTICE.md', 'LICENSE', 'references/evidence.md', 'assets/config.example.json',
                'assets/es-memory-warehouse.service', 'assets/es-memory-warehouse.timer')
    for name in required:
        assert resources.joinpath(name).is_file(), name
    assert moyuan.__version__ in resources.joinpath('NOTICE.md').read_text(encoding='utf-8')
    assert moyuan.AdaptiveMemoryAdapter and moyuan.ColBERTServiceBackend
    assert moyuan.LearnedMemoryFactory and moyuan.Qwen3Embedding and moyuan.Qwen3Reranker
    with tempfile.TemporaryDirectory(prefix='moyuan-wheel-') as tmp:
        service = configured_service(Path(tmp) / 'memory.db', {'rag': {'mode': 'adaptive'}}, lambda _: '')
        try:
            now = time.time()
            service.ingest(moyuan.HumanMessage('alice', 'dm', 'alice', '我喜欢青鸟项目', now))
            service.ingest(moyuan.HumanMessage('bob', 'dm', 'bob', '我喜欢海鸥项目', now))
            service.drain()
            contexts = {}
            for route, query in (('graph', '青鸟关系'), ('hierarchical', '总结青鸟'), ('colbert', '精确青鸟')):
                result = service.context('dm', 'alice', query)
                assert result.count > 0 and '青鸟' in result.text and '海鸥' not in result.text, route
                contexts[route] = result.count
            assert service.status()['index_pending'] == 0
            server = moyuan.MCPServer(service, scope='dm', author='alice')
            init = server.handle({'jsonrpc': '2.0', 'id': 1, 'method': 'initialize'})
            assert init['result']['serverInfo']['version'] == moyuan.__version__
            service.forget('dm', 'alice')
            service.sync_index()
            assert service.context('dm', 'alice', '青鸟').count == 0
            assert service.context('dm', 'bob', '海鸥').count > 0
        finally:
            service.shutdown()
        messages = '\n'.join(json.dumps(item) for item in (
            {'jsonrpc': '2.0', 'id': 1, 'method': 'initialize'},
            {'jsonrpc': '2.0', 'method': 'notifications/initialized'},
            {'jsonrpc': '2.0', 'id': 2, 'method': 'tools/list'})) + '\n'
        process = subprocess.run([sys.executable, '-I', '-m', 'moyuan', 'mcp',
            '--db', str(Path(tmp) / 'mcp.db'), '--scope', 'dm', '--author', 'alice'],
            input=messages, encoding='utf-8', capture_output=True, timeout=20)
        assert process.returncode == 0, process.stderr
        replies = [json.loads(line) for line in process.stdout.splitlines()]
        assert len(replies) == 2 and replies[0]['id'] == 1 and replies[1]['id'] == 2
        assert replies[0]['result']['serverInfo']['version'] == moyuan.__version__
        assert {tool['name'] for tool in replies[1]['result']['tools']} == {'memory.recall', 'memory.status'}
    result = {'version': moyuan.__version__, 'package_file': str(package),
              'isolated_python': sys.flags.isolated == 1,
              'resources_checked': list(required), 'adaptive_routes': contexts,
              'identity_isolation': True, 'outbox_acknowledged': True, 'forget_verified': True,
              'mcp_version': init['result']['serverInfo']['version'],
              'mcp_subprocess_newline_protocol': True,
              'learned_models_exercised': False}
    Path(sys.argv[1]).write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
