#!/usr/bin/env bash
# Linux. Use a clean clone and an active virtualenv with Git, pip, setuptools and wheel.
set -euo pipefail
cd "$(dirname "$0")/.."
test -n "$VIRTUAL_ENV"
export PYTHONDONTWRITEBYTECODE=1
python scripts/verify_import.py
mkdir -p .agent-tmp
tmp=$(mktemp -d "$PWD/.agent-tmp/check.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
python scripts/restore_baseline.py "$tmp"
python - "$tmp" <<'PY'
import hashlib, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
index = json.loads((root / "docs/provenance/2.4.7-inputs.json").read_bytes())
bad = [p for p,h in index.items() if hashlib.sha256((root/p).read_bytes()).hexdigest()!=h]
if len(index) != 163 or bad:
    raise SystemExit(f"2.4.7 inputs mismatch {bad}")
print("2.4.7 baseline verified", len(index))
PY
mkdir "$tmp/wheels" "$tmp/base"
build() {
    python -m pip wheel -q --no-cache-dir --no-deps --no-build-isolation --no-index "$@"
}
build -w "$tmp/wheels" . ./extensions/code ./extensions/retrieval/moyuan-*/
build -w "$tmp/base" "$tmp"
python scripts/verify_import.py --rebuilt "$tmp/wheels"
python -m pip install -q --no-index --no-deps --target "$tmp/main-lib" "$tmp"/wheels/moyuan_{memory,code}-*.whl
PYTHONPATH="$tmp/main-lib" python -m moyuan demo > "$tmp/demo.json"
python - "$tmp/demo.json" <<'PY'
import sys,json
result = json.load(open(sys.argv[1],encoding="utf-8"))
if not result["owner_context"] or result["other_context"] == result["owner_context"]:
    raise SystemExit("Demo did not separate owners")
print("Main demo OK")
PY
PYTHONPATH="$tmp/main-lib" python -m unittest discover -s extensions/code/tests
python -m pip install -q --no-index --no-deps --target "$tmp/rc8-lib" "$tmp"/base/*.whl "$tmp"/wheels/moyuan_{kag,chinese,budget,token,evidence,attributed,record,order,conditional}_*.whl
PYTHONPATH="$tmp/rc8-lib" python scripts/smoke_rc8.py

