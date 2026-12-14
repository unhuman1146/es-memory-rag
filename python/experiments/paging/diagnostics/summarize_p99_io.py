import gzip
import json
from pathlib import Path
from statistics import median
from collections import Counter
from context_tail_study import REPORT, stats


def read(filename):
    with gzip.open(REPORT/filename,'rt',encoding='utf8') as f:
        return json.load(f)


def describe(group):
    med=lambda fn:round(median(fn(r) for r in group),4)
    return dict(n=len(group),total=med(lambda r:r['total']),commit=med(lambda r:r['commit']),
        flush=med(lambda r:r['times'].get('wal.FlushFileBuffers',0)),write=med(lambda r:r['times'].get('wal.WriteFile',0)),
        share=med(lambda r:r['times'].get('wal.FlushFileBuffers',0)/r['total']),
        disk_writes=med(lambda r:sum(d['writes'] for d in r['disk'])),
        disk_bytes=med(lambda r:sum(d['write_bytes'] for d in r['disk'])),
        disk_write_ms=med(lambda r:sum(d['write_ms'] for d in r['disk'])),
        disk_idle_ms=med(lambda r:sum(d['idle_ms'] for d in r['disk'])),
        wal_growth=med(lambda r:r['wal_growth']),
        wal_flush_gte_10=sum(r['times'].get('wal.FlushFileBuffers',0)>=10 for r in group),
        db_flush=sum(r['counts'].get('db.FlushFileBuffers',0) for r in group),
        sleep=sum(r['counts'].get('Sleep',0) for r in group),
        failed=sum(bool(d[-1]) for r in group for d in r['detail']))


if __name__=='__main__':
    runs=read('context-p99-disk-natural.json.gz')
    for name in ('original','continuous','all'):
        group=[r for b in runs if name=='all' or b['mode']==name for r in b['samples']]
        for title,r in [('typical',[r for r in group if r['total']<=1]),('long',[r for r in group if r['total']>10])]:
            if r:
                print(name,title,describe(r))
