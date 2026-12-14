"""校验交付文件，并用独立验收的原始样本重新计算延迟。"""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "性能验收"


def verify_files():
    manifest = (ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8")
    entries = manifest.splitlines()
    for line in entries:
        expected, name = line.split("  ", 1)
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            raise SystemExit(f"找不到交付文件　{name}")
        with path.open("rb") as source:
            actual = hashlib.file_digest(source, "sha256").hexdigest()
        if actual != expected:
            raise SystemExit(f"SHA-256 不匹配　{name}")
    print(f"SHA-256 校验通过，共 {len(entries)} 个文件。")


def main():
    verify_files()
    data = json.loads((EVIDENCE / "context-p99-holdout.json").read_bytes())
    runs = [run for run in data["runs"] if run["arm"] == "default"]
    samples = sorted(ms for run in runs for ms in run["samples"])
    count = len(samples)
    p95 = samples[math.ceil(0.95 * count) - 1]
    p99 = samples[math.ceil(0.99 * count) - 1]
    print(f"默认配置共 {count:,} 次，P50 {median(samples):.4f} ms，"
          f"P95 {p95:.4f} ms，P99 {p99:.4f} ms。")
    print(f"最大值 {samples[-1]:.4f} ms，超过 10 ms 的调用共 "
          f"{sum(ms > 10 for ms in samples)} 次。")
    with (EVIDENCE / "context-p99-reproduced-flushes.csv").open(
        encoding="utf-8-sig", newline=""
    ) as source:
        slow = [row for row in csv.DictReader(source) if float(row["total_ms"]) > 10]
    slow_flushes = sum(float(row["wal_flush_ms"]) > 10 for row in slow)
    print(f"另一次诊断的 {len(slow)} 条长停顿中，有 {slow_flushes} 条 WAL 同步刷盘超过 10 ms。")


if __name__ == "__main__":
    main()
