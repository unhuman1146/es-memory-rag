"""Inspect the old total-only samples and collect new, paired stage timings."""
import csv
import hashlib
import json
import math
import os
import sys
import tempfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from statistics import mean, median

from verify_context_reuse_wheels import ROOT, execute

TMP = ROOT / '.agent-tmp'
REPORT = ROOT / 'reports'
OLD = '2.4.7+ctxreuse.2'
NEW = '2.4.7+ctxreuse.3'
ORDER = (0,1,1,0,0,1,1,0,0,1,1,0)
OLD_HASH = '2e712bd63230fb5fef7a22311caee4b671223b6b542d48d45246c64a7cc8dc8f'


def quantile(x, p):
    return sorted(x)[math.ceil(p*len(x))-1]


def stats(x):
    return dict(n=len(x), p50=median(x), p95=quantile(x,.95), p99=quantile(x,.99), maximum=max(x),
                over=sum(t>1 for t in x), equal=sum(t==1 for t in x))


def source_samples():
    raw = json.loads((REPORT/'context-hotpath-data.json').read_text(encoding='utf8'))
    slow, n = [], 0
    for k,row in enumerate(raw['runs'], 1):
        if row['version'] != OLD:
            continue
        n += 1
        for i,t in enumerate(row['samples']):
            if t>1:
                slow.append(dict(run=n, run_in_original_schedule=k, sample=i+1, block=i//20+1,
                                 offset_in_block=i%20+1, total_ms=t))
    assert n==6 and len(slow)==98
    with (REPORT/'context-tail-98.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=slow[0].keys())
        writer.writeheader()
        writer.writerows(slow)
    print('old slow:',stats([r['total_ms'] for r in slow]),'by run:',dict(Counter(r['run'] for r in slow)),flush=True)
    return slow


@contextmanager
def installation(version):
    with tempfile.TemporaryDirectory(dir=TMP) as tmp:
        target = Path(tmp)/'pkg'
        wheel = ROOT/'src'/f'moyuan_memory-{version}-py3-none-any.whl'
        if version == OLD:
            assert hashlib.sha256(wheel.read_bytes()).hexdigest() == OLD_HASH
        env = dict(os.environ,TMP=tmp,TEMP=tmp,TMPDIR=tmp,PYTHONPATH=str(target),
                   PIP_DISABLE_PIP_VERSION_CHECK='1',PYTHONIOENCODING='utf8')
        execute(['-m','pip','install','--no-index','--no-deps','--no-cache-dir','--no-compile',
                 '--target',str(target),str(wheel)],env,isolated=False)
        meta = json.loads(execute(['-c','import json, moyuan, importlib.metadata as m; '
                'print(json.dumps([moyuan.__version__,m.version("moyuan-memory"),moyuan.__file__]))'],env))
        assert meta[:2]==[version,version] and Path(meta[2]).is_relative_to(target)
        yield env,Path(tmp)


def attribution(runs):
    rows = [r for rr in runs for r in rr]
    slow = [r for r in rows if r['total']>1]
    fast = [r for r in rows if r['total']<=1]
    keys = [k for k in rows[0] if k != 'total']
    medians = {k:median(r[k] for r in fast) for k in keys}
    winners = Counter(max(keys,key=lambda k:r[k]-medians[k]) for r in slow)
    delta = mean(r['total'] for r in slow)-mean(r['total'] for r in fast)
    phases = {}
    for k in keys:
        a,b = mean(r[k] for r in fast),mean(r[k] for r in slow)
        phases[k] = dict(fast_mean=a,slow_mean=b,delta=b-a,share=(b-a)/delta,largest_excess=winners[k])
    return dict(n=len(rows),slow=len(slow),fast=len(fast),delta=delta,phases=phases)


def diagnose():
    source_samples()
    runs = []
    with installation(OLD) as (env,tmp):
        for _ in range(6):
            output = tmp/'phases.json'
            execute([str(TMP/'profile_context_tail.py'),str(output)],env)
            runs.append(json.loads(output.read_text()))
    (REPORT/'context-tail-replay.json').write_text(json.dumps(runs,separators=(',',':')),encoding='utf8')
    print(json.dumps(attribution(runs),indent=2))


if __name__ == '__main__':
    diagnose()
