"""Exclusive wall-clock phases on the populated, single-thread lexical context fixture."""
import argparse
import cProfile
import hashlib
import json
import math
import pstats
import sqlite3
import tempfile
import uuid
from collections import Counter
from contextlib import closing, contextmanager, ExitStack
from functools import wraps
from pathlib import Path
from statistics import median, mean
from time import perf_counter_ns as clock
from unittest.mock import patch

from moyuan import HumanMessage, MemoryService
from moyuan.adapters.chat_path import ChatPath
from moyuan.retrieval import ScopeAdapter
from moyuan.scripts.memory_engine import MemoryEngine
from moyuan.scripts import memory_engine
from moyuan import retrieval

ROOT = Path(__file__).resolve().parents[1]
NOW = 1780000000


def summary(values):
    return dict(mean=mean(values), p50=median(values), p95=sorted(values)[math.ceil(.95*len(values))-1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--json')
    parser.add_argument('--cprofile', action='store_true')
    args = parser.parse_args()
    acc = Counter()
    calls = Counter()
    stack = []
    @contextmanager
    def timed(name):
        child = [0]
        stack.append(child)
        start = clock()
        try:
            yield
        finally:
            elapsed = clock()-start
            stack.pop()
            if stack:
                stack[-1][0] += elapsed
            acc[name] += elapsed-child[0]
    class ObservedConnection(sqlite3.Connection):
        def execute(self, sql, *params):
            if sql.startswith('BEGIN IMMEDIATE'):
                with timed('reserve writer'):
                    return super().execute(sql,*params)
            if sql.startswith(('INSERT INTO my_receipts','DELETE FROM my_receipts')):
                with timed('receipt statements'):
                    return super().execute(sql,*params)
            return super().execute(sql,*params)
        def __exit__(self,*exc):
            if self.in_transaction:
                with timed('transaction commit/exit'):
                    return super().__exit__(*exc)
            return super().__exit__(*exc)
    original_connect = sqlite3.connect
    def connect(*args,**kw):
        return original_connect(*args, factory=ObservedConnection, **kw)
    def wrap(func, name):
        @wraps(func)
        def measured(*args,**kw):
            calls[func.__qualname__] += 1
            with timed(name):
                return func(*args,**kw)
        return measured
    with tempfile.TemporaryDirectory(dir=ROOT/'.agent-tmp') as d, ExitStack() as cleanup:
        cleanup.enter_context(patch('sqlite3.connect',connect))
        service = MemoryService(Path(d)/'probe.db',clock=lambda:NOW)
        cleanup.callback(service.shutdown)
        service.ingest(HumanMessage('m1','scope','author','我住在泉州。',NOW-1))
        service.drain()
        def query():
            return service.context('scope','author','泉州',proactive=False)
        ref = query()
        assert ref.count and '泉州' in ref.text
        with service.store.lock(), service.store.context_engine() as engine:
            db = engine.db
            assert db.execute('PRAGMA synchronous').fetchone()[0] == 2
            assert db.execute('PRAGMA journal_mode').fetchone()[0] == 'wal'
            before = db.execute('select count(*) from my_receipts').fetchone()[0]
        sql = []
        db.set_trace_callback(sql.append)
        query()
        db.set_trace_callback(None)
        statements = Counter(s.partition(' ')[0].upper() for s in sql)
        by_id = sum(s.upper().startswith('SELECT * FROM MEMORIES WHERE ID=') for s in sql)
        print('SQL per call',dict(statements),'memory reads by ID',by_id)
        if args.cprofile:
            profile = cProfile.Profile()
            with profile:
                for _ in range(100):
                    query()
            pstats.Stats(profile).strip_dirs().sort_stats('cumtime').print_stats(28)
        # Instrument file-lock entry/exit without attributing their enclosed query to the lock.
        original_lock = service.store.lock
        @contextmanager
        def lock(*args, **kw):
            manager = original_lock(*args, **kw)
            with timed('file lock enter/exit'):
                manager.__enter__()
            try:
                yield
            finally:
                with timed('file lock enter/exit'):
                    manager.__exit__(None,None,None)
        cleanup.enter_context(patch.object(service.store,'lock',lock))
        for obj,method,label in (
            (service,'_resume_logical_erasures','erasure/state'),
            (service,'_state','erasure/state'),
            (ChatPath,'inject','retrieval/render'),
            (ChatPath,'_authority_batch','authority checks'),
            (ChatPath,'_authority_reason','authority checks'),
            (ScopeAdapter,'_hydrate','authority checks'),
            (retrieval,'authorized_row','authority checks'),
            (MemoryEngine,'injection_allowed','authority checks'),
            (memory_engine,'local_day','render date'),
        ):
            cleanup.enter_context(patch.object(obj,method,wrap(getattr(obj,method),label)))
        samples = []
        for i in range(130):
            acc.clear()
            calls.clear()
            start = clock()
            result = query()
            total = clock()-start
            assert result.text == ref.text and result.count == ref.count and not db.in_transaction
            if i >= 10:
                acc['other'] = total-sum(acc.values())
                samples.append({**{k:v/1e6 for k,v in acc.items()},'total':total/1e6})
        assert db.execute('select count(*) from my_receipts').fetchone()[0]-before == 131 + 100*args.cprofile
        data = dict(phases={k:summary([s.get(k,0.) for s in samples]) for k in samples[0]},
                    sql=dict(statements), reads_by_id=by_id, calls=dict(calls),
                    hits=ref.count, text_sha256=hashlib.sha256(ref.text.encode()).hexdigest())
        # A separately timed disk reference using the same rows, settings and statements.
        owner, items = db.execute('SELECT owner,items FROM my_receipts WHERE id=?', (ref.receipt,)).fetchone()
        with closing(original_connect(service.store.path)) as direct:
            direct.execute('PRAGMA synchronous=FULL')
            direct.execute('PRAGMA secure_delete=ON')
            assert direct.execute('PRAGMA journal_mode').fetchone()[0] == 'wal'
            floor = []
            for i in range(130):
                start = clock()
                with direct:
                    direct.execute('INSERT INTO my_receipts VALUES(?,?,?,?,0)', (uuid.uuid4().hex, owner, NOW, items))
                    direct.execute('DELETE FROM my_receipts WHERE at<?', (NOW - 86400,))
                elapsed = clock() - start
                if i >= 10:
                    floor.append(elapsed / 1e6)
            data['durable_write_only_ms'] = summary(floor)
            assert db.execute('select count(*) from my_receipts').fetchone()[0]-before == 261 + 100*args.cprofile
        print(json.dumps(data,indent=1))
        if args.json:
            Path(args.json).write_text(json.dumps(data,indent=2),encoding='utf8')


if __name__=='__main__':
    main()
