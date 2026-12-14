"""Run a Pylint case in a fresh offline Python process."""
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def check(tree, scratch, deps, number, phases, *, collect_calls=False):
    env = {}
    for name in ("SystemRoot", "WINDIR", "COMSPEC", "PATHEXT", "SystemDrive"):
        if name in os.environ:
            env[name] = os.environ[name]
    if collect_calls:
        env["BENCH_CALL_EDGES"] = "1"
    with TemporaryDirectory(prefix="tests-", dir=scratch) as name:
        env.update(TEMP=name, TMP=name, USERPROFILE=name, APPDATA=name, LOCALAPPDATA=name)
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-X", "utf8", str(Path(__file__).with_name("checks.py")),
             str(tree), name, str(deps / "deps2"), str(deps / "deps3"), number,
             ",".join(map(str, phases))],
            cwd=tree, env=env, capture_output=True, encoding="utf-8", timeout=45,
        )
    if result.returncode != 0:
        raise RuntimeError(f"Offline check process failed with {result.returncode}: {result.stderr[-1500:]}")
    return json.loads(result.stdout)


def apply_gold(tree, patch):
    result = subprocess.run(
        ["git", "-C", str(tree), "apply", "--whitespace=nowarn", "-"],
        input=patch.encode(), capture_output=True, timeout=20,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace")[-1600:])


def short(rows):
    return [{key: row[key] for key in ("phase", "passed", "observed")} for row in rows]
