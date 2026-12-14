"""Original uninstrumented public context() timing, complete samples and durable receipt checks."""
import argparse
import hashlib
import io
import json
import random
import sqlite3
import tempfile
from contextlib import closing, ExitStack, redirect_stdout
from itertools import permutations
from pathlib import Path
from context_tail_study import OLD, NEW, ROOT, TMP, REPORT, execute, installation, stats

REFERENCE=1.185


def child(mode):
    from context_sqlite_probe import run
    from p99_policies import policy
    with tempfile.TemporaryDirectory(dir=TMP) as temp, policy(mode) as proofs:
        path=Path(temp)/'probe.db'
        with redirect_stdout(io.StringIO()) as log:
            samples=run(path)['normal']
        assert len(samples)==120 and 'verified receipt delta 396' in log.getvalue()
        assert 'connects 0 CREATE TABLE IF NOT EXISTS 0 CREATE INDEX IF NOT EXISTS 0 table_info 0' in log.getvalue()
        with closing(sqlite3.connect(path)) as audit:
            assert audit.execute('PRAGMA integrity_check').fetchall()==[('ok',)]
            assert audit.execute('SELECT count(*),count(distinct id) FROM my_receipts').fetchone()==(440,440)
        if mode=='reserve':
            assert proofs and all(p[1]==p[3] for p in proofs)
        return dict(samples=samples,reservations=len(proofs))


def compare(screen,selected):
    if screen:
        variants=[('default',NEW),('reserve',NEW),('checkpoint8',NEW)]
        # Every permutation once, six independently instantiated stores per arm.
        sequences=list(permutations(range(3)))
        random.Random(12739).shuffle(sequences)
        batches=[sequences]
    else:
        variants=[('previous',OLD),('default',NEW)]
        if selected:
            variants.append((selected,NEW))
        # Independent holdout, 3 batches of 8 fresh processes per arm (2,880 calls).
        batches=[]
        rng=random.Random(534291)
        for _ in range(3):
            if len(variants)==2:
                sequences=[(0,1),(1,0)]*4
            else:
                sequences=list(permutations(range(3)))+[(0,1,2),(2,1,0)]
            rng.shuffle(sequences)
            batches.append(sequences)
    results=[]
    with ExitStack() as stack:
        envs={v:stack.enter_context(installation(v))[0] for v in dict.fromkeys(ver for _,ver in variants)}
        for batch,orders in enumerate(batches,1):
            for block,order in enumerate(orders,1):
                for idx in order:
                    mode,v=variants[idx]
                    raw=json.loads(execute([__file__,'--child','default' if mode=='previous' else mode],envs[v]))
                    results.append(dict(batch=batch,block=block,arm=mode,version=v,**raw))
            for mode,_ in variants:
                data=[t for r in results if r['arm']==mode and r['batch']==batch for t in r['samples']]
                print('batch',batch,mode,stats(data),'long',sum(t>10 for t in data),flush=True)
    filename='context-p99-screen.json' if screen else 'context-p99-holdout.json'
    (REPORT/filename).write_text(json.dumps(dict(reference=REFERENCE,runs=results,
        hashes={v:hashlib.sha256((ROOT/'src'/f'moyuan_memory-{v}-py3-none-any.whl').read_bytes()).hexdigest() for _,v in variants}),separators=(',',':')),encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--child',choices=['default','reserve','checkpoint8'])
    p.add_argument('--screen',action='store_true')
    p.add_argument('--candidate',choices=['reserve','checkpoint8'])
    a=p.parse_args()
    if a.child:
        print(json.dumps(child(a.child)))
    else:
        compare(a.screen,a.candidate)
