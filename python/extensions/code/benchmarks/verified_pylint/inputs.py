"""Retrieve only the selected Pylint instances and their pinned Python sources."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

TASK_DATA = "princeton-nlp/SWE-bench_Verified"
SOURCE_DATA = "ScalingIntelligence/swe-bench-verified-codebase-content"
REPO = "pylint-dev/pylint"
PINS = {
    "4551": "99589b08de8c5a2c6cc61e13a37420a868c80599",
    "4604": "1e55ae64624d28c5fe8b63ad7979880ee2e6ef3f",
    "6386": "754b487f4d892e3d4872b6fc7468a71db4e31c13",
    "6528": "273a8b25620467c1e5686aa8d2a1dbb8c02c78d0",
    "8898": "1f8c4d9eb185c16a2c1d881c054f015e1c2eb334",
}


def read_json(url, max_bytes):
    for attempt in range(3):
        try:
            with urlopen(url, timeout=55) as response:
                body = response.read(max_bytes + 1)
            if len(body) > max_bytes:
                raise ValueError("Unexpected size of dataset response")
            return json.loads(body)
        except HTTPError as exc:
            if (exc.code != 429 and exc.code < 500) or attempt == 2:
                raise
        except (TimeoutError, URLError):
            if attempt == 2:
                raise
        time.sleep(2 * (attempt + 1))


def select(dataset, config, column, values):
    params = {"dataset": dataset, "config": config, "split": "test", "length": 100,
              "where": " OR ".join(f"\"{column}\" = '{value}'" for value in values)}
    data = read_json("https://datasets-server.huggingface.co/filter?" + urlencode(params), 7_500_000)
    if data["num_rows_total"] > 100:
        raise ValueError("Unexpected pagination for a bounded dataset query")
    return [item["row"] for item in data["rows"]]


def fetch(selected):
    ids = ["pylint-dev__pylint-" + number for number in selected]
    tasks = {row["instance_id"]: row for row in select(TASK_DATA, "default", "instance_id", ids)}
    manifests = {row["instance_id"]: row["files"]
                 for row in select(SOURCE_DATA, "problem_files", "instance_id", ids)}
    inputs = {}
    wanted = set()
    for number, instance in zip(selected, ids, strict=True):
        task = tasks[instance]
        if task["repo"] != REPO or task["base_commit"] != PINS[number]:
            raise ValueError("The selected issue or its base commit changed")
        files = {}
        for row in manifests[instance]:
            name = row["file_path"]
            path = PurePosixPath(name)
            if path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name:
                raise ValueError("Unexpected source path")
            if name.startswith("pylint/") and name.endswith(".py"):
                files[name] = row["content_hash"]
        if not 100 <= len(files) <= 300 or "pylint/__init__.py" not in files:
            raise ValueError("Production package is incomplete")
        inputs[number] = {"task": task, "hashes": files}
        wanted.update(files.values())

    hashes = sorted(wanted)
    chunks = [hashes[start:start + 35] for start in range(0, len(hashes), 35)]

    def fetch_chunk(chunk):
        records = select(SOURCE_DATA, "file_content", "hash", chunk)
        found = {row["hash"]: row["content"] for row in records}
        if set(found) != set(chunk):
            raise ValueError("Missing source archive entries")
        for digest, content in found.items():
            if hashlib.sha256(content.encode()).hexdigest() != digest:
                raise ValueError("Source archive hash mismatch")
        return found

    sources = {}
    with ThreadPoolExecutor(max_workers=4) as executor:
        for found in executor.map(fetch_chunk, chunks):
            sources.update(found)
            print(f"Verified {len(sources)}/{len(hashes)} distinct source files.", flush=True)
    return {"tasks": inputs, "sources": sources}


def materialize(bundle, number, root):
    for name, digest in bundle["tasks"][number]["hashes"].items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(bundle["sources"][digest].encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh input archive path.")
    bundle = fetch(tuple(PINS))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    staged = args.output.with_suffix(".writing")
    with gzip.open(staged, "wt", encoding="utf-8", compresslevel=6) as handle:
        json.dump(bundle, handle, ensure_ascii=False, separators=(",", ":"))
    staged.replace(args.output)


if __name__ == "__main__":
    main()
