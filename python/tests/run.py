"""Run baseline and regression tests; bind JSON and log to the same inputs/run."""
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time
import traceback
import unittest
import uuid

ROOT = Path(__file__).resolve().parents[1]


def input_files(root):
    """Fingerprint runtime, test fixtures and packaging inputs, excluding caches."""
    paths = [root / name for name in ('pyproject.toml', 'requirements-test.txt')]
    for name in ('src', 'tests', 'tools', 'examples'):
        paths.extend(p for p in (root / name).rglob('*') if p.is_file()
                     and '__pycache__' not in p.parts and p.suffix != '.pyc'
                     and not any(part.endswith('.egg-info') for part in p.parts))
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(paths) if p.is_file()}


class Tee:
    def __init__(self, terminal, log):
        self.terminal, self.log = terminal, log

    def write(self, text):
        self.terminal.write(text)
        self.log.write(text)
        return len(text)

    def flush(self):
        self.terminal.flush()
        self.log.flush()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    (ROOT / '.agent-tmp').mkdir(exist_ok=True)
    (ROOT / '.test-temp').mkdir(exist_ok=True)
    tempfile.tempdir = str(ROOT / '.test-temp')
    sys.path.insert(0, str(ROOT / 'src'))
    started = time.perf_counter()
    report = {'schema': 2, 'run_id': uuid.uuid4().hex,
              'version': None,
              'started_utc': datetime.now(timezone.utc).isoformat(),
              'scope': 'new-only' if '--new-only' in argv else 'full',
              'input_files': input_files(ROOT),
              'run': 0, 'passed': 0, 'failures': 0, 'errors': 0, 'skipped': []}
    log_path = ROOT / 'test-run.log'
    exit_code = 1
    with log_path.open('w', encoding='utf-8', newline='\n') as log:
        with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
            print('MOYUAN TEST RUN ' + report['run_id'])
            print(json.dumps({k: report[k] for k in ('scope', 'started_utc')},
                             ensure_ascii=False))
            try:
                import moyuan
                report['version'] = moyuan.__version__
                print('MOYUAN VERSION ' + report['version'])
                with tempfile.TemporaryDirectory(prefix='moyuan-baseline-') as tmp:
                    base = Path(tmp)
                    ignored = shutil.ignore_patterns('__pycache__', '*.pyc')
                    shutil.copytree(ROOT / 'src/moyuan/scripts', base / 'scripts', ignore=ignored)
                    shutil.copytree(ROOT / 'tests/baseline', base / 'scripts',
                                    dirs_exist_ok=True, ignore=ignored)
                    shutil.copytree(ROOT / 'src/moyuan/adapters', base / 'adapters', ignore=ignored)
                    shutil.copytree(ROOT / 'src/moyuan/assets', base / 'assets')
                    sys.path[:0] = [str(base), str(base / 'scripts')]
                    suite = unittest.TestSuite()
                    if '--new-only' not in argv:
                        suite.addTests(unittest.TestLoader().discover(str(base / 'scripts'), pattern='test_*.py'))
                    suite.addTests(unittest.TestLoader().discover(str(ROOT / 'tests'), pattern='test_*.py'))
                    result = unittest.TextTestRunner(stream=sys.stderr, verbosity=2).run(suite)
                    report.update(run=result.testsRun,
                                  passed=result.testsRun-len(result.failures)-len(result.errors)-len(result.skipped),
                                  failures=len(result.failures), errors=len(result.errors),
                                  skipped=[{'test': str(t), 'reason': why} for t, why in result.skipped])
                    exit_code = int(not result.wasSuccessful())
            except BaseException as exc:
                traceback.print_exc()
                report.update(errors=report['errors'] + 1, runner_error=type(exc).__name__)
                exit_code = 1
            report['inputs_stable'] = report['input_files'] == input_files(ROOT)
            if not report['inputs_stable']:
                print('ERROR: source/test inputs changed during this run; verification is stale')
                exit_code = 1
            report['finished_utc'] = datetime.now(timezone.utc).isoformat()
            report['elapsed_seconds'] = round(time.perf_counter() - started, 6)
            report['exit_code'] = exit_code
            print('MOYUAN TEST RUN COMPLETE ' + report['run_id'])
            print(json.dumps({k: report[k] for k in ('run', 'passed', 'failures', 'errors', 'exit_code')},
                             ensure_ascii=False))
    report['log_sha256'] = hashlib.sha256(log_path.read_bytes()).hexdigest()
    (ROOT / 'test-results.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n',
                                           encoding='utf-8')
    return exit_code


if __name__ == '__main__':
    raise SystemExit(main())
