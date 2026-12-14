"""Exercise the release evidence boundary using isolated runner subprocesses."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('moyuan_release_metadata', ROOT / 'tools/release_metadata.py')
metadata = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(metadata)


class ReleaseEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='moyuan-evidence-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for name in ('src/moyuan/scripts', 'src/moyuan/adapters', 'src/moyuan/assets',
                     'tests/baseline', 'tools'):
            (self.root / name).mkdir(parents=True, exist_ok=True)
        (self.root / 'src/moyuan/version.py').write_text("__version__ = '2.4.1'\n", encoding='utf-8')
        (self.root / 'src/moyuan/__init__.py').write_text('from .version import __version__\n', encoding='utf-8')
        shutil.copyfile(ROOT / 'tests/run.py', self.root / 'tests/run.py')
        shutil.copyfile(ROOT / 'tools/release_metadata.py', self.root / 'tools/release_metadata.py')

    def run_fixture(self, extra=''):
        source = ('import unittest\nclass Fixture(unittest.TestCase):\n'
                  '    def test_pass(self):\n        self.assertTrue(True)\n' + extra)
        (self.root / 'tests/test_fixture.py').write_text(source, encoding='utf-8')
        proc = subprocess.run([sys.executable, str(self.root / 'tests/run.py')],
                              cwd=self.root, capture_output=True, text=True, timeout=30)
        report = json.loads((self.root / 'test-results.json').read_text(encoding='utf-8'))
        return proc, report

    def test_runner_binds_log_version_counts_time_and_inputs(self):
        proc, result = self.run_fixture()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(result['version'], '2.4.1')
        self.assertEqual(result['passed'], 1)
        self.assertTrue(result['inputs_stable'])
        self.assertIn('tools/release_metadata.py', result['input_files'])
        self.assertEqual(metadata.validate_result(self.root, require_full=True), result)

    def test_missing_sdk_and_skips_are_reported_not_passed(self):
        proc, result = self.run_fixture('    @unittest.skip("SDK absent")\n'
                                       '    def test_optional(self):\n        pass\n')
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual((result['run'], result['passed'], len(result['skipped'])), (2, 1, 1))
        with patch.dict(os.environ, {}, clear=True):
            evidence = metadata.generate(self.root)
        self.assertEqual(evidence['hermes_sdk']['status'], 'not_configured')
        self.assertEqual(evidence['status'], 'recorded_suite_with_coverage_gaps')
        text = (self.root / 'VERIFICATION.md').read_text(encoding='utf-8')
        self.assertIn('1 跳过', text)
        self.assertIn('SDK absent', text)
        with self.assertRaisesRegex(ValueError, 'zero skipped'):
            metadata.validate_result(self.root, require_full=True)

    def test_changed_tool_and_log_are_rejected(self):
        self.run_fixture()
        log = self.root / 'test-run.log'
        original_log = log.read_bytes()
        log.write_bytes(original_log + b'changed')
        with self.assertRaisesRegex(ValueError, 'does not match'):
            metadata.validate_result(self.root)
        log.write_bytes(original_log)
        tool = self.root / 'tools/release_metadata.py'
        tool.write_bytes(tool.read_bytes() + b'\n# changed\n')
        with self.assertRaisesRegex(ValueError, 'inputs changed'):
            metadata.validate_result(self.root)

    def test_test_failure_still_returns_nonzero_and_cannot_be_released(self):
        proc, result = self.run_fixture('    def test_fail(self):\n        self.fail("fixture failure")\n')
        self.assertEqual(proc.returncode, 1)
        self.assertEqual(result['failures'], 1)
        self.assertEqual(result['passed'], 1)
        with self.assertRaisesRegex(ValueError, 'failure'):
            metadata.validate_result(self.root)

    def test_second_run_replaces_both_artifacts(self):
        _, first = self.run_fixture()
        _, second = self.run_fixture()
        self.assertNotEqual(first['run_id'], second['run_id'])
        log = (self.root / 'test-run.log').read_text(encoding='utf-8')
        self.assertNotIn(first['run_id'], log)
        self.assertEqual(metadata.validate_result(self.root)['run_id'], second['run_id'])

    def test_import_failure_replaces_previous_success_artifacts(self):
        _, first = self.run_fixture()
        (self.root / 'src/moyuan/__init__.py').write_text('raise RuntimeError("cannot import")\n',
                                                       encoding='utf-8')
        proc, second = self.run_fixture()
        self.assertEqual(proc.returncode, 1)
        self.assertNotEqual(first['run_id'], second['run_id'])
        self.assertEqual(second['runner_error'], 'RuntimeError')
        self.assertEqual(second['errors'], 1)
        self.assertIn('cannot import', (self.root / 'test-run.log').read_text(encoding='utf-8'))

    def test_user_version_lock_allows_patch_100_and_rejects_25(self):
        version=self.root/'src/moyuan/version.py'
        version.write_text("__version__ = '2.4.100'\n",encoding='utf-8')
        proc,result=self.run_fixture()
        self.assertEqual(proc.returncode,0)
        self.assertEqual(metadata.validate_result(self.root)['version'],'2.4.100')
        version.write_text("__version__ = '2.5.0'\n",encoding='utf-8')
        self.run_fixture()
        with self.assertRaisesRegex(ValueError,'user version lock'):metadata.validate_result(self.root)


if __name__ == '__main__':
    unittest.main()
