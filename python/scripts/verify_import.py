"""Compare source with the original distributions. Run from the import snapshot."""
from hashlib import sha256
import json
from pathlib import Path
import tomllib
from zipfile import ZipFile
import argparse

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs/provenance"


def read(name):
    return json.loads((DOC / name).read_text("utf-8"))


def matches(label, expected, data):
    changed = sorted(n for n, digest in expected.items()
                     if n not in data or sha256(data[n]).hexdigest() != digest)
    extra = sorted(set(data) - set(expected))
    if changed or extra:
        raise SystemExit(f"{label} changed or absent {changed}, extra {extra}")
    print(label, len(expected), "matched")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuilt", type=Path, help="Directory of rebuilt wheels")
    args = parser.parse_args()
    version = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]["version"]
    core = "moyuan_memory-" + version + "-py3-none-any.whl"
    core_inputs = {**read("core-wheels.json"), **read("python-final.json")}
    index = {core: core_inputs[core], **read("addon-wheels.json")}
    for wheel, row in index.items():
        entries = row["package"]
        matches(wheel, entries, {p: (ROOT / p).read_bytes() for p in entries})
        if args.rebuilt:
            prefix = ("src/" if wheel == core else "extensions/code/"
                      if wheel.startswith("moyuan_code-") else
                      str(Path(next(iter(entries))).parent.as_posix()) + "/")
            expected = {n.removeprefix(prefix): h for n, h in entries.items()}
            with ZipFile(args.rebuilt / wheel) as z:
                if z.testzip() is not None:
                    raise SystemExit(f"Broken ZIP {wheel}")
                matches("Rebuilt " + wheel, expected, {n: z.read(n) for n in z.namelist()
                                                       if ".dist-info/" not in n and not n.endswith("/")})


if __name__ == "__main__":
    main()

