"""Randomized adjacent pairs on two FULL/WAL databases, holding Python and workload fixed."""
import json
import random
import sqlite3
import sys
import tempfile
from contextlib import closing, ExitStack
from pathlib import Path
from time import perf_counter_ns as clock
from unittest.mock import patch
from context_tail_study import NEW, TMP, REPORT, installation, execute, stats


def child(tmp, seed):
    from moyuan import HumanMessage, MemoryService
    from moyuan.storage import RECEIPT_COLUMNS
    now = 1780000000
    rng = random.Random(seed)
    state = {'active':False, 'commit_ns':0, 'count':0}
    original = sqlite3.connect
    class Connection(sqlite3.Connection):
        def __exit__(self,*exc):
            if not state['active'] or not self.in_transaction:
                return super().__exit__(*exc)
            start = clock()
            try:
                return super().__exit__(*exc)
            finally:
                state['commit_ns'] += clock()-start
                state['count'] += 1
    names = ['rowid','without']
    rng.shuffle(names)
    stores = {}
    with ExitStack() as stack:
        stack.enter_context(patch('sqlite3.connect',lambda *a,**kw:original(*a,factory=Connection,**kw)))
        expected = None
        for name in names:
            path=tmp/f'{name}.db'
            if name=='rowid':
                with closing(original(path)) as seed_db:
                    seed_db.execute(f'CREATE TABLE my_receipts({RECEIPT_COLUMNS})')
                    # A read-only view retains the historical layout at startup.
                    seed_db.execute('CREATE VIEW legacy_ids AS SELECT rowid FROM my_receipts')
            svc=MemoryService(path,clock=lambda:now)
            stores[name]=svc
            stack.callback(svc.shutdown)
            svc.ingest(HumanMessage('m1','scope','author','我住在泉州。',now-1))
            svc.drain()
            for _ in range(10):
                ref=svc.context('scope','author','泉州',proactive=False)
            if expected is None:
                expected=ref.text
            assert ref.count==1 and ref.text==expected
            with svc.store.lock(),svc.store.context_engine() as e:
                assert bool(e.db.execute("PRAGMA table_list('my_receipts')").fetchone()[4])==(name=='without')
                assert e.db.execute('PRAGMA synchronous').fetchone()[0]==2 and e.db.execute('PRAGMA journal_mode').fetchone()[0]=='wal'
        # Balanced AB/BA within each process; adjacent calls are never concurrent.
        orders = [('rowid','without'),('without','rowid')] * 120
        rng.shuffle(orders)
        data=[]
        start_round=clock()
        for order in orders:
            pair={}
            for name in order:
                state.update(active=True,commit_ns=0,count=0)
                start=clock()
                answer=stores[name].context('scope','author','泉州',proactive=False)
                elapsed=clock()-start
                state['active']=False
                assert answer.text==expected and answer.count==1 and state['count']==1
                pair[name]=dict(total=elapsed/1e6,commit=state['commit_ns']/1e6,offset=(start-start_round)/1e6)
            data.append(pair)
        for svc in stores.values():
            with closing(original(svc.store.path)) as audit:
                assert audit.execute('SELECT count(*),count(distinct id) FROM my_receipts').fetchone()==(250,250)
    return data


if __name__=='__main__':
    if len(sys.argv)>1:
        with tempfile.TemporaryDirectory(dir=TMP) as tmp:
            print(json.dumps(child(Path(tmp),int(sys.argv[1]))))
    else:
        rounds=[]
        with installation(NEW) as (env,tmp):
            for seed in range(6):
                rounds.append(json.loads(execute([__file__,str(11411+seed)],env)))
        (REPORT/'context-tail-layout-pairs.json').write_text(json.dumps(rounds,separators=(',',':')),encoding='utf8')
        for name in ('rowid','without'):
            all_rows=[p[name] for run in rounds for p in run]
            print(name,stats([r['total'] for r in all_rows]),'commit >2 ms',sum(r['commit']>2 for r in all_rows))
