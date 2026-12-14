"""Minimal MCP tools façade for a trusted host process.

The server intentionally exposes a small, identity-bound surface.  The model
does not choose ``scope`` or ``author``; the host process supplies them when
constructing :class:`MCPServer`.  Writes and erasure are disabled unless the
host explicitly opts in with ``allow_write`` / ``allow_forget``.

``serve_stdio`` implements newline-delimited UTF-8 JSON-RPC for MCP stdio.
The previous release's Content-Length frames are also accepted as a legacy
custom transport. Each response uses the framing of its corresponding request.
"""
from __future__ import annotations

import json
import sys
import time
from typing import Any, Mapping

from .contracts import HumanMessage
from .version import __version__


class MCPError(RuntimeError):
    pass


class MCPServer:
    def __init__(self, memory, *, scope: str, author: str,
                 allow_write: bool = False, allow_forget: bool = False):
        if not scope or not author:
            raise ValueError('MCPServer requires a trusted scope and author')
        self.memory = memory
        self.scope = scope
        self.author = author
        self.allow_write = bool(allow_write)
        self.allow_forget = bool(allow_forget)

    def tool_schema(self) -> list[dict[str, Any]]:
        tools = [
            {'name': 'memory.recall', 'description': 'Recall identity-scoped reference memories for the current user.',
             'inputSchema': {'type': 'object', 'properties': {'query': {'type': 'string'}},
                             'required': ['query'], 'additionalProperties': False}},
            {'name': 'memory.status', 'description': 'Get queue and retrieval health for the memory profile.',
             'inputSchema': {'type': 'object', 'properties': {}, 'additionalProperties': False}},
        ]
        if self.allow_write:
            tools.append({'name': 'memory.remember',
                          'description': 'Queue a note about the current user for operator review. '
                                         'It never changes relationship state, boundaries or mood.',
                          'inputSchema': {'type': 'object', 'properties': {'text': {'type': 'string'}},
                                          'required': ['text'], 'additionalProperties': False}})
        if self.allow_forget:
            tools.append({'name': 'memory.forget', 'description': 'Erase all memories for the current user.',
                          'inputSchema': {'type': 'object', 'properties': {}, 'additionalProperties': False}})
        return tools

    @staticmethod
    def _text(value: Any, *, max_chars: int = 200_000) -> str:
        if not isinstance(value, str) or not value.strip() or len(value) > max_chars:
            raise MCPError('text must be a non-empty string within the size limit')
        return value

    def call_tool(self, name: str, args: Mapping[str, Any] | None = None) -> dict[str, Any]:
        if args is None:
            args = {}
        if not isinstance(args, Mapping):
            raise MCPError('tool arguments must be an object')
        allowed = {'memory.recall': {'query'}, 'memory.status': set(),
                   'memory.remember': {'text'}, 'memory.forget': set()}
        if name not in allowed:
            raise MCPError('unknown tool')
        if set(args) - allowed[name]:
            raise MCPError('unsupported tool argument')
        if name == 'memory.recall':
            query = self._text(args.get('query'), max_chars=10_000)
            # A model-generated query is not evidence of a human initiating a
            # sensitive topic. Only the trusted host may call context(False).
            context = self.memory.context(self.scope, self.author, query, proactive=True)
            return {'content': [{'type': 'text', 'text': context.text}],
                    'isError': False, 'meta': {'count': context.count, 'receipt': context.receipt,
                                               'source': context.mode}}
        if name == 'memory.status':
            return {'content': [{'type': 'text', 'text': json.dumps(self.memory.status(), ensure_ascii=False)}],
                    'isError': False}
        if name == 'memory.remember':
            if not self.allow_write:
                raise MCPError('memory.remember is disabled by host policy')
            text = self._text(args.get('text'))
            key = 'mcp:' + str(time.time_ns())
            # The model wrote this text. It must not act as the human's own
            # words: no state/boundary change, and facts wait for approval.
            result = self.memory.ingest(HumanMessage(key, self.scope, self.author, text, time.time()),
                                        origin='tool')
            return {'content': [{'type': 'text', 'text': json.dumps(result, ensure_ascii=False)}],
                    'isError': False}
        if name == 'memory.forget':
            if not self.allow_forget:
                raise MCPError('memory.forget is disabled by host policy')
            count = self.memory.forget(self.scope, self.author)
            return {'content': [{'type': 'text', 'text': json.dumps({'erased': count})}], 'isError': False}
        raise MCPError('unknown tool')

    def handle(self, request: Mapping[str, Any]) -> dict[str, Any] | None:
        """Handle one JSON-RPC request. Notifications return ``None``."""
        if not isinstance(request, Mapping):
            return self._error(None, -32600, 'Invalid Request')
        method = request.get('method')
        request_id = request.get('id')
        if (request.get('jsonrpc') != '2.0' or not isinstance(method, str)
                or ('id' in request and type(request_id) not in (int, str))):
            return self._error(None, -32600, 'Invalid Request')
        if 'id' not in request:
            # Notifications have no reply and cannot invoke write tools.
            return None
        try:
            params = request.get('params', {})
            if not isinstance(params, Mapping):
                raise MCPError('params must be an object')
            if method == 'initialize':
                result = {'protocolVersion': '2025-06-18',
                          'capabilities': {'tools': {}},
                          'serverInfo': {'name': 'moyuan-memory', 'version': __version__}}
            elif method == 'ping':
                result = {}
            elif method == 'tools/list':
                result = {'tools': self.tool_schema()}
            elif method == 'tools/call':
                arguments = params.get('arguments', {})
                if not isinstance(arguments, Mapping):
                    raise MCPError('tool arguments must be an object')
                result = self.call_tool(str(params.get('name', '')), arguments)
            else:
                return self._error(request_id, -32601, 'Method not found')
            return {'jsonrpc': '2.0', 'id': request_id, 'result': result}
        except MCPError as exc:
            return self._error(request_id, -32602, str(exc))
        except Exception as exc:
            return self._error(request_id, -32000, type(exc).__name__)

    @staticmethod
    def _error(request_id, code, message):
        return {'jsonrpc': '2.0', 'id': request_id, 'error': {'code': code, 'message': message}}

    def serve_stdio(self, stdin=None, stdout=None) -> None:
        """Serve bounded newline JSON messages, accepting legacy header frames."""
        stdin, stdout = stdin or sys.stdin.buffer, stdout or sys.stdout.buffer
        maximum = 2_000_000
        while True:
            line = stdin.readline(maximum + 1)
            if not line:
                return
            if len(line) > maximum:
                return
            if not line.strip():
                continue
            legacy = line.lower().startswith(b'content-length:')
            try:
                payload = line
                if legacy:
                    headers = {}
                    header_size = 0
                    while line not in (b'\r\n', b'\n'):
                        header_size += len(line)
                        if not line or header_size > 8192:
                            return
                        key, value = line.decode('ascii').split(':', 1)
                        key = key.lower().strip()
                        if key in headers:
                            return
                        headers[key] = value.strip()
                        line = stdin.readline(8193)
                    length = int(headers.get('content-length', '0'))
                    if not 0 < length <= maximum:
                        return
                    payload = stdin.read(length)
                    if len(payload) != length:
                        return
                request = json.loads(payload.decode('utf-8'))
                response = self.handle(request)
            except (ValueError, UnicodeDecodeError):
                if legacy:
                    return  # Unknown frame boundary; cannot safely resynchronize.
                response = self._error(None, -32700, 'Parse error')
            if response is not None:
                data = json.dumps(response, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
                if legacy:
                    stdout.write(('Content-Length: %d\r\n\r\n' % len(data)).encode('ascii') + data)
                else:
                    stdout.write(data + b'\n')
                stdout.flush()

