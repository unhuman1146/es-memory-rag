"""Measure local MemoryService.context latency. Install the 2.4.7 wheel first."""
import argparse
import csv
from contextlib import closing
import gc
import json
import math
import os
from pathlib import Path
import platform
import random
import sqlite3
import statistics
import tempfile
import time
from moyuan import HumanMessage, MemoryService

p = argparse.ArgumentParser()
p.add_argument('--out', type=Path, required=True)
args = p.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
sizes = [8, 32, 64, 128, 256]
rows = []
rng = random.Random(247)
with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp)
    for size in sizes:
        db = folder / f'{size}.db'
        service = MemoryService(db)
        assert service.status()['version'] == '2.4.7'
        for i in range(size):
            sentence = '我住在上海' if i == 0 else f'我喜欢编号{i:04d}的画册'
            assert service.ingest(HumanMessage(f'input-{i}', 'class', 'A', sentence, time.time()))['status'] == 'queued'
        assert service.drain() == size
        with closing(sqlite3.connect(db)) as conn:
            count = conn.execute("SELECT COUNT(*) FROM memories WHERE profile!='archived' AND purged=0 AND deleted_at IS NULL").fetchone()[0]
        assert count == size, (size,count)
    for block in range(1, 4):
        order = sizes.copy()
        rng.shuffle(order)
        for position, size in enumerate(order, 1):
            service = MemoryService(folder / f'{size}.db')
            for i in range(35):
                start = time.perf_counter_ns()
                result = service.context('class','A','常住')
                elapsed = time.perf_counter_ns() - start
                assert '上海' in result.text
                if i >= 5:
                    rows.append([block,position,size,i-4,elapsed])
    del service
    gc.collect()
with (args.out/'timings.csv').open('w',encoding='utf-8',newline='') as f:
    w = csv.writer(f)
    w.writerow(['block','position','active_records','trial','elapsed_ns'])
    w.writerows(rows)
summary = {}
for n in sizes:
    ms = sorted(r[-1]/1e6 for r in rows if r[2] == n)
    summary[n] = dict(samples=len(ms),median=statistics.median(ms),p90=ms[math.ceil(.90*len(ms))-1], min=min(ms),max=max(ms))
info = dict(version='2.4.7',platform=platform.platform(),python=platform.python_version(),
            sqlite=sqlite3.sqlite_version, logical_cpus=os.cpu_count(),query='常住',seed=247,
            collected_local=time.strftime('%Y-%m-%d %H:%M:%S %z'),summary=summary)
(args.out/'timings-summary.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(info,ensure_ascii=False,indent=2))
