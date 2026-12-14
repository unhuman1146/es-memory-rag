import importlib.util
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("mam_rag_benchmark", ROOT / "examples" / "mam_rag_benchmark.py")
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class BenchmarkTests(unittest.TestCase):
    def test_offline_end_to_end_uses_project_adapters(self):
        report = MODULE.run_benchmark(MODULE.load_fixture(), k=3)
        self.assertEqual(report["documents"], 7)
        self.assertEqual(report["queries"], 6)
        self.assertIn("graph", report["adapter_status"])
        self.assertIn("raptor", report["adapter_status"])
        self.assertIn("colbert", report["adapter_status"])
        self.assertGreaterEqual(report["controller"]["metrics"]["recall_at_k"], 0.5)
        routes = {row["route"] for row in report["controller"]["details"]}
        self.assertIn("graph", routes)
        self.assertIn("hierarchical", routes)

    def test_metrics_are_bounded(self):
        row = MODULE.metrics(["a", "b", "c"], {"b"}, 3)
        for value in row.values():
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, 1.0)

    def test_cli_writes_json_and_markdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(MODULE.main(["--output-dir", tmp]), 0)
            self.assertTrue((Path(tmp) / "mam_rag_results.json").exists())
            self.assertTrue((Path(tmp) / "mam_rag_results.md").exists())


if __name__ == "__main__":
    unittest.main()
