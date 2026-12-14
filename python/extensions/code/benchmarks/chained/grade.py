"""Validate the sealed fixture and score concrete outputs."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from . import fixture

WORKER = Path(__file__).with_name("worker.py")


def run_cases(files: dict[str, str], cases: list[dict], *, trace_calls: bool = False) -> list[dict]:
    # Only inputs are sent to the candidate worker. The expected results stay
    # with this evaluator and are never loaded into the tested repository.
    payload = {
        "files": files,
        "calls": [{"entry": case["entry"], "payload": case["payload"]} for case in cases],
        "trace_calls": trace_calls,
    }
    env = {key: value for key, value in os.environ.items() if key.upper() in
           {"SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "LANG", "LC_ALL"}}
    try:
        run = subprocess.run(
            [sys.executable, "-I", "-B", "-X", "utf8", str(WORKER)], env=env,
            input=json.dumps(payload, ensure_ascii=False), capture_output=True,
            encoding="utf-8", errors="replace", timeout=10,
        )
    except subprocess.TimeoutExpired:
        values = [{"error": "timeout"} for _ in cases]
    else:
        if run.returncode:
            values = [{"error": "candidate_worker_failed"} for _ in cases]
        else:
            values = json.loads(run.stdout)
    if len(values) != len(cases):
        raise RuntimeError("fixture worker returned an incorrect result count")
    results = []
    for case, result in zip(cases, values, strict=True):
        # Canonical JSON distinguishes booleans and integers.
        passed = ("actual" in result
                  and json.dumps(result["actual"], sort_keys=True) == json.dumps(case["expected"], sort_keys=True))
        results.append({"id": case["id"], "passed": passed, **result})
    return results


def preflight() -> dict:
    base = fixture.healthy()
    modern = fixture.version_two(base)
    public = fixture.public_cases()
    stage_one = [case for case in public if case["phase"] == 1]
    hidden = fixture.hidden_cases()
    all_cases = public + hidden
    indexed = {case["id"]: case for case in all_cases}
    assert set(indexed) == {fault.case for fault in fixture.FAULTS}
    assert all(row["passed"] for row in run_cases(base, stage_one))
    assert all(row["passed"] for row in run_cases(modern, all_cases))
    assert all(not row["passed"] for row in run_cases(fixture.seed(base), stage_one))
    assert all(not row["passed"] for row in run_cases(fixture.seed(modern), all_cases))
    assert all(row.get("error") == "KeyError"
               for row in run_cases(base, [case for case in public if case["phase"] == 2]))
    isolated = []
    for fault in fixture.FAULTS:
        row = run_cases(fixture.seed(modern, (fault,)), [indexed[fault.case]])[0]
        assert not row["passed"] and "actual" in row, fault.case
        isolated.append(fault.case)
    return {"golden_passed": len(all_cases), "isolated_faults_detected": isolated,
            "public": len(public), "hidden": len(hidden), "fixtures": fixture.masked_fingerprints()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--snapshots", type=Path)
    args = parser.parse_args()
    if args.preflight:
        print(json.dumps(preflight(), ensure_ascii=False))
    else:
        snapshots = json.loads(args.snapshots.read_bytes())
        visible = fixture.public_cases()
        sealed = fixture.hidden_cases()
        scored = {}
        for arm, files in snapshots.items():
            checks = []
            for ticket in fixture.TICKETS:
                subset = {name: code for name, code in files.items()
                          if name.startswith(ticket + "_") or name == "wire.py"}
                checks.extend(run_cases(subset, [case for case in visible + sealed if case["ticket"] == ticket]))
            scored[arm] = checks
        # Hidden outputs and payloads stay in the evaluator.
        print(json.dumps({arm: [{"id": r["id"], "passed": r["passed"],
                                 **({"error": r["error"]} if "error" in r else {})}
                                for r in checks] for arm, checks in scored.items()}))


if __name__ == "__main__":
    main()
