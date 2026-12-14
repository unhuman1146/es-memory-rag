"""Offline tests for the separate 2.4.7 retrieval environment."""
import importlib
import unittest
from pathlib import Path
import tomllib

import moyuan
import moyuan_conditional_memory as rc8


class ConditionalReadTests(unittest.TestCase):
    def test_distribution_imports(self):
        self.assertEqual(moyuan.__version__, "2.4.7")
        configs = sorted(Path(__file__).resolve().parents[1].glob("extensions/retrieval/*/pyproject.toml"))
        self.assertEqual(len(configs), 10)
        for path in configs:
            project = tomllib.loads(path.read_text("utf-8"))
            for module in project["tool"]["setuptools"]["py-modules"]:
                with self.subTest(module=module):
                    importlib.import_module(module)

    def test_reread_uses_score_margin_and_depth_limit(self):
        candidates = [1, 2, 3]
        cfg = {"trigger": 0.5, "depth": 2}
        self.assertEqual(rc8.reread(candidates, candidates, [.99, .01, 0], .98, cfg), [])
        self.assertEqual(rc8.reread(candidates, candidates, [.51, .5, .4], .1, cfg), [1, 2])
        self.assertEqual(rc8.reread([1], [1], [.6], .1, cfg), [])

    def test_boundary_respects_probes(self):
        self.assertEqual(rc8.boundary_docs(list(range(20)), {6, 8, 10, 11, 12},
                                           {"start": 8, "end": 12}), [8, 10, 11])

    def test_profile_requires_policy(self):
        with self.assertRaises(ValueError):
            rc8.from_config({}, memory_profile="personal_timeline")


if __name__ == "__main__":
    unittest.main()

