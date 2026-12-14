"""Adjacent real context calls; same Python, two WAL files, one initial allocation difference."""
import ctypes as C
import gzip
import json
import msvcrt
import random
import sqlite3
import sys
import tempfile
from collections import Counter
from contextlib import ExitStack,closing
from pathlib import Path
from time import perf_counter_ns as clock
from unittest.mock import patch
from context_tail_study import NEW,TMP,REPORT,installation,execute,stats
from probe_win_sqlite_io import Calls
from sample_flush_disk import disk_counter
from p99_policies import reserve,file_size,RESERVE


def child(seed):
    from moyuan import HumanMessage,MemoryService
    rng=random.Random(seed)
    real=sqlite3.connect
    with tempfile.TemporaryDirectory(dir=TMP) as temp, ExitStack() as end:
        read=end.enter_context(disk_counter())
        log=Calls(read)
        end.enter_context(log.watch())
        class Connection(sqlite3.Connection):
            def __exit__(self,*exc):
                if not log.active or not self.in_transaction:
                    return super().__exit__(*exc)
                log.commits+=1
                log.commit=clock()
                try:
                    return super().__exit__(*exc)
                finally:
                    log.commit_end=clock()
        end.enter_context(patch('sqlite3.connect',lambda *a,**kw:real(*a,factory=Connection,**kw)))
        stores={}
        proof={}
        names=['default','reserve']
        rng.shuffle(names)
        expected=None
        for index,mode in enumerate(names):
            path=Path(temp)/str(index)/'probe.db'
            svc=MemoryService(path,clock=lambda:1780000000)
            stores[mode]=svc
            end.callback(svc.shutdown)
            svc.ingest(HumanMessage('m1','scope','author','我住在泉州。',1779999999))
            svc.drain()
            answer=svc.context('scope','author','泉州',proactive=False)
            if expected is None:
                expected=answer.text
            assert answer.text==expected and answer.count==1
            wal=Path(str(path)+'-wal')
            with svc.store.lock(),svc.store.context_engine() as engine,engine.local_context_transaction():
                assert engine.db.execute('PRAGMA synchronous').fetchone()[0]==2
                with wal.open('r+b',buffering=0) as file:
                    fd=msvcrt.get_osfhandle(file.fileno())
                    before=file_size(fd)
                    if mode=='reserve':
                        assert reserve(fd)
                with wal.open('rb',buffering=0) as file:
                    after=file_size(msvcrt.get_osfhandle(file.fileno()))
            assert before[1]==after[1] and (mode!='reserve' or after[0]>=RESERVE)
            proof[mode]=[before,after]
            for _ in range(3):
                assert svc.context('scope','author','泉州',proactive=False).text==expected
        orders=[('default','reserve'),('reserve','default')]*128
        rng.shuffle(orders)
        data=[]
        for order in orders:
            pair={}
            for mode in order:
                svc=stores[mode]
                log.path=Path(str(svc.store.path)+'-wal')
                log.begin()
                start=clock()
                answer=svc.context('scope','author','泉州',proactive=False)
                log.end(start,(clock()-start)/1e6)
                assert answer.count==1 and answer.text==expected
                r=log.samples.pop()
                assert r['counts'].get('wal.FlushFileBuffers')==1
                pair[mode]=[r['total'],r['commit'],r['times']['wal.FlushFileBuffers'],r['times']['wal.WriteFile'],
                            r['wal_growth'],r['disk'][0]['write_ms'],r['disk'][0]['idle_ms']]
            data.append(pair)
        for mode,svc in stores.items():
            with Path(str(svc.store.path)+'-wal').open('rb',buffering=0) as f:
                allocation=file_size(msvcrt.get_osfhandle(f.fileno()))
                proof[mode].append(allocation)
                if mode=='reserve':
                    assert allocation[0]>=RESERVE and allocation[1]<RESERVE
            with closing(real(svc.store.path)) as audit:
                assert audit.execute('select count(*),count(distinct id) from my_receipts').fetchone()==(260,260)
        return dict(proof=proof,pairs=data)


if __name__=='__main__':
    if sys.argv[1:]:
        print(json.dumps(child(int(sys.argv[1]))))
    else:
        runs=[]
        with installation(NEW) as (env,tmp):
            for seed in range(16):
                runs.append(json.loads(execute([__file__,str(seed+52031)],env)))
        with gzip.open(REPORT/'context-p99-allocation-pairs.json.gz','wt',encoding='utf8',compresslevel=3) as f:
            json.dump(runs,f,separators=(',',':'))
        for mode in ('default','reserve'):
            all_r=[p[mode] for run in runs for p in run['pairs']]
            print(mode,stats([r[0] for r in all_r]),'long flushes',sum(r[2]>10 for r in all_r),'proof',runs[0]['proof'][mode])
