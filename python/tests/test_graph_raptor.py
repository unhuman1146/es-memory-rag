import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from moyuan.graph_raptor import GraphRAGBackend, RaptorBackend


DOCS = [
    {"id": "alice", "text": "Alice 与 Bob 在墨渊项目中协作。"},
    {"id": "bob", "text": "Bob 负责 GraphRAG 图谱，和 Carol 共享项目数据。"},
    {"id": "carol", "text": "Carol 负责 RAPTOR 长文档摘要。"},
    {"id": "unrelated", "text": "天气预报与项目无关。"},
]


class GraphRaptorTests(unittest.TestCase):
    def test_graph_local_expands_entity_neighbour(self):
        backend = GraphRAGBackend(DOCS)
        rows = backend.search("Alice 和谁协作？", limit=3)
        self.assertEqual(backend.availability["mode"], "local")
        self.assertTrue(rows)
        self.assertIn("alice", {row["id"] for row in rows})
        self.assertIn("graph_seed", rows[0]["metadata"])

    def test_graph_official_cli_is_explicitly_reported(self):
        backend = GraphRAGBackend(cli_path="graphrag", workspace="missing", method="global")
        status = backend.availability
        self.assertEqual(status["mode"], "official-cli")
        self.assertFalse(status["available"])

    @patch("subprocess.run")
    def test_graph_official_cli_uses_positional_query(self, run):
        run.return_value = type("Completed", (), {"returncode": 0, "stdout": '{"results": [{"text": "ok"}]}', "stderr": ""})()
        backend = GraphRAGBackend(cli_path="graphrag", workspace="workspace", method="local")
        self.assertEqual(backend.search("A 和 B", limit=1)[0]["text"], "ok")
        command = run.call_args.args[0]
        self.assertEqual(command[2], "A 和 B")
        self.assertNotIn("--query", command)

    @patch("moyuan.graph_raptor._post_json", return_value={"results": [{"id": "g", "content": "graph result", "score": .8}]})
    def test_graph_http_adapter_normalises_service(self, call):
        backend = GraphRAGBackend(endpoint="http://127.0.0.1:9999/query")
        rows = backend.search("关系", limit=2)
        self.assertEqual(rows[0]["id"], "g")
        self.assertEqual(rows[0]["source"], "graph")
        call.assert_called_once()

    def test_remote_plaintext_frontier_endpoints_are_rejected(self):
        with self.assertRaises(ValueError):
            GraphRAGBackend(endpoint="http://example.com/query")
        with self.assertRaises(ValueError):
            RaptorBackend(endpoint="http://example.com/query")

    def test_raptor_local_builds_multiple_levels(self):
        docs = [{"id": str(i), "text": "项目主题 %d：GraphRAG 与 RAPTOR 证据。" % i} for i in range(8)]
        backend = RaptorBackend(docs, branch_factor=2)
        rows = backend.search("RAPTOR 证据", limit=8)
        self.assertEqual(backend.availability["mode"], "local")
        self.assertTrue(any(row["metadata"]["level"] > 0 for row in rows))

    def test_raptor_tree_file_and_engine_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tree.json"
            path.write_text(json.dumps({"nodes": [{"id": "root", "summary": "层级摘要", "level": 1}]}), encoding="utf-8")
            file_backend = RaptorBackend(tree_path=str(path))
            self.assertEqual(file_backend.availability["mode"], "tree-file")
            self.assertEqual(file_backend.search("层级", limit=1)[0]["id"], "root")

        class Engine:
            def retrieve(self, query=None, top_k=10):
                return [{"id": "engine", "text": query, "score": 1.0}][:top_k]

        engine_backend = RaptorBackend(engine=Engine())
        self.assertEqual(engine_backend.availability["mode"], "retrieval-augmentation-object")
        self.assertEqual(engine_backend.search("真实树", limit=1)[0]["id"], "engine")

        class TupleEngine:
            def retrieve(self, query=None, top_k=10):
                return ("层级上下文", {"level": 2})

        tuple_backend = RaptorBackend(engine=TupleEngine())
        row = tuple_backend.search("层级", limit=1)[0]
        self.assertEqual(row["text"], "层级上下文")
        self.assertEqual(row["metadata"]["layer_information"]["level"], 2)


if __name__ == "__main__":
    unittest.main()
