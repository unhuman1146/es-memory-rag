"""Disposable schema control and tail summary; all writes are in new fixture databases."""
import io
import json
import statistics as st
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

from context_tail_study import ROOT, REPORT, TMP, OLD, installation, execute, quantile, stats, attribution


def breakdown():
    rows = [r for run in json.loads((REPORT/'context-tail-replay.json').read_text()) for r in run]
    phases = list(rows[0])[:-1]
    for name,group in [('<=1',[r for r in rows if r['total']<=1]),('1..2',[r for r in rows if 1<r['total']<=2]),
                       ('>2',[r for r in rows if r['total']>2])]:
        print(name,len(group),{k:round(st.median(r[k] for r in group),4) for k in [*phases,'total']})
    a=attribution([[r for r in rows if r['total']<=2]])
    print('ordinary excess',[(k,round(v['share'],3),v['largest_excess']) for k,v in a['phases'].items()])


def run_fixture(variant):
    import moyuan.storage as storage
    from context_sqlite_probe import run
    if variant == 'one-tree':
        old = 'delivered INTEGER NOT NULL DEFAULT 0);'
        assert storage.SCHEMA.count(old)==1
        storage.SCHEMA = storage.SCHEMA.replace(old,old[:-1]+' WITHOUT ROWID;')
    with tempfile.TemporaryDirectory(dir=TMP) as tmp:
        with redirect_stdout(io.StringIO()):
            samples=run(Path(tmp)/'test.db')['normal']
        print(json.dumps(samples))


if __name__=='__main__':
    if len(sys.argv)>1:
        run_fixture(sys.argv[1])
    else:
        breakdown()
        with installation(OLD) as (env, tmp):
            readings = {'old':[], 'one-tree':[]}
            for name in ('old','one-tree','one-tree','old','old','one-tree'):
                samples = json.loads(execute([__file__, name], env))
                readings[name].extend(samples)
            for name, samples in readings.items():
                print(name,stats(samples))
