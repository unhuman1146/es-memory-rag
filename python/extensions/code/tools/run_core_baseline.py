"""Run the released core's existing tests against a fresh, offline installation."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
VERSION = "2.4.7+ctxreuse.3"
WHEEL_SHA = "91e061aee1e699912064c582b847ff4282a4231aa4aac53544a021980a877697"
TESTS = (
    "test_context_connection_reuse.py",
    "test_context_hotpath.py",
    "test_context_tail.py",
)
# Legacy fixtures ingest events at Unix times 100 and 200. Use the same fixed
# clock as the release check so a nightly lottery cannot touch unrelated rows.
LEGACY_RUNNER = """
import sys
import unittest
from unittest.mock import patch

from moyuan import MemoryService
import test_v247_fixes as cases

def service_at_fixture_time(*args, **kwargs):
    return MemoryService(*args, clock=lambda: 201, **kwargs)

with patch.object(cases, 'MemoryService', service_at_fixture_time):
    suite = unittest.defaultTestLoader.loadTestsFromModule(cases)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
sys.exit(not result.wasSuccessful())
"""


def file_hash(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def run_core(source: Path, legacy: Path, output: Path) -> bool:
    wheel = source / f"moyuan_memory-{VERSION}-py3-none-any.whl"
    if file_hash(wheel) != WHEEL_SHA:
        raise SystemExit(f"unexpected wheel fingerprint: {wheel.name}")
    files = [*(source / name for name in TESTS), legacy]
    hashes = {path.name: file_hash(path) for path in files}
    output.mkdir(parents=True, exist_ok=True)
    results = []
    log = []

    with TemporaryDirectory(prefix="core-baseline-", dir=output) as raw:
        tmp = Path(raw)
        tests = tmp / "src"
        tests.mkdir()
        (tmp / ".agent-tmp").mkdir()
        for path in files:
            target = tests / path.name
            shutil.copyfile(path, target)
            if file_hash(target) != hashes[path.name]:
                raise RuntimeError(f"test input changed during copy: {path.name}")

        env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "PIP_"))}
        env.update(TMP=str(tmp), TEMP=str(tmp), TMPDIR=str(tmp),
                   PIP_CONFIG_FILE=os.devnull, PIP_NO_INDEX="1")

        def run(args, label, *, check=True):
            process = subprocess.run(
                args, cwd=tests, env=env, capture_output=True,
                encoding="utf-8", errors="replace", timeout=120,
            )
            log.append(f"=== {label} (exit {process.returncode}) ===\n"
                       f"{process.stdout}{process.stderr}")
            if check and process.returncode:
                raise RuntimeError(log[-1])
            return process

        try:
            venv = tmp / "venv"
            host = [sys.executable, "-I", "-B", "-X", "utf8"]
            run(host + ["-m", "venv", "--without-pip", str(venv)], "fresh venv")
            python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
            run(host + ["-m", "pip", "--python", str(python),
                        "--disable-pip-version-check", "install", "--no-index",
                        "--no-deps", "--no-cache-dir", "--no-compile", str(wheel)],
                "offline wheel installation")
            command = [str(python), "-B", "-X", "utf8"]
            probe = json.loads(run(command + ["-I", "-c", (
                "import json, sqlite3, sys, moyuan; from pathlib import Path; "
                "assert Path(moyuan.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()); "
                "print(json.dumps(dict(python=sys.version.split()[0], "
                "sqlite=sqlite3.sqlite_version, version=moyuan.__version__)))"
            )], "installed version").stdout)
            if probe["version"] != VERSION:
                raise RuntimeError(f"unexpected imported version: {probe['version']}")

            for name in TESTS + (legacy.name,):
                args = ["-c", LEGACY_RUNNER] if name == legacy.name else [name, "-v"]
                process = run(command + args, name, check=False)
                match = re.search(r"^Ran (\d+) tests? in ([0-9.]+)s", process.stderr, re.M)
                detail = {
                    key: int(re.search(rf"\b{key}=(\d+)", process.stderr).group(1))
                    if re.search(rf"\b{key}=(\d+)", process.stderr) else 0
                    for key in ("failures", "errors", "skipped")
                }
                results.append(dict(suite=name, tests=int(match[1]) if match else 0,
                                    seconds=float(match[2]) if match else None,
                                    exit_code=process.returncode, **detail))

            demo = json.loads(run(command + ["-I", "-m", "moyuan", "demo"], "core CLI demo").stdout)
            demo_ok = (demo["status"]["version"] == VERSION
                       and "喜欢 咖啡" in demo["owner_context"]
                       and "咖啡" not in demo["other_context"])
        finally:
            (output / "core-baseline.log").write_text("\n".join(log), encoding="utf-8")

    inputs_stable = file_hash(wheel) == WHEEL_SHA and all(
        file_hash(path) == hashes[path.name] for path in files
    )
    passed = (inputs_stable and demo_ok
              and all(row["tests"] and row["exit_code"] == 0 for row in results))
    summary = dict(**probe, wheel_sha256=WHEEL_SHA, test_sha256=hashes,
                   inputs_stable=inputs_stable, legacy_clock=201,
                   cli_demo_passed=demo_ok, passed=passed, suites=results)
    (output / "core-baseline.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False))
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="directory containing the released wheel and context tests")
    parser.add_argument("legacy", type=Path, help="original test_v247_fixes.py")
    parser.add_argument("--output", type=Path, default=ROOT / "evidence")
    args = parser.parse_args()
    sys.exit(not run_core(args.source.resolve(), args.legacy.resolve(), args.output.resolve()))
