import tempfile
import unittest

import moyuan
from moyuan import MemoryService
from moyuan.mcp_server import MCPServer


class VersionIntegrationTests(unittest.TestCase):
    def test_public_version_and_mcp_identity_are_22(self):
        self.assertEqual(moyuan.__version__, '2.4.7+ctxreuse.4')
        result = MCPServer(object(), scope='scope', author='author').handle(
            {'jsonrpc': '2.0', 'id': 1, 'method': 'initialize', 'params': {}})
        self.assertEqual(result['result']['serverInfo']['version'], moyuan.__version__)

    def test_memory_service_health_reports_22(self):
        with tempfile.TemporaryDirectory() as root:
            service = MemoryService(root + '/memory.db')
            try:
                self.assertEqual(service.status()['version'], moyuan.__version__)
            finally:
                service.shutdown()


if __name__ == '__main__':
    unittest.main()
