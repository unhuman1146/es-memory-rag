"""Single-threaded lifecycle A/B/C on a disposable, populated lexical store."""
import math
import sqlite3
import tempfile
import zipfile
from collections import Counter
from contextlib import contextmanager, nullcontext
from itertools import permutations
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import moyuan
from moyuan import HumanMessage, MemoryService
from moyuan.scripts.memory_engine import load_config
from moyuan.storage import ServiceEngine

ROOT = Path(__file__).resolve().parents[1]
NOW = 1780000000
QUESTION = '泉州'


@contextmanager
def reopen_initialized(path):
    """Same connection settings/config read, on an already migrated test DB."""
    engine = ServiceEngine.__new__(ServiceEngine)
    engine.cfg = load_config()
    engine.db = sqlite3.connect(path, timeout=15)
    try:
        engine.db.row_factory = sqlite3.Row
        for pragma in ('journal_mode=WAL','synchronous=NORMAL','busy_timeout=15000',
                       'foreign_keys=ON','synchronous=FULL','secure_delete=ON'):
            engine.db.execute('PRAGMA ' + pragma)
        yield engine
    finally:
        engine.close()


def run(path, observer=None):
    service = MemoryService(path, clock=lambda: NOW)
    service.ingest(HumanMessage('m1', 'scope', 'author', '我住在泉州。', NOW - 1))
    service.drain()
    query = lambda: service.context('scope', 'author', QUESTION, proactive=False)
    reference = query()
    assert reference.count and '泉州' in reference.text
    store = service.store
    entry = 'context_engine' if hasattr(store, 'context_engine') else 'engine'
    traced = []
    connect = sqlite3.connect
    def trace_connection(*args, **kwargs):
        connection = connect(*args, **kwargs)
        connection.set_trace_callback(traced.append)
        return connection
    if entry == 'context_engine':
        with store.lock(), store.context_engine() as held:
            held.db.set_trace_callback(traced.append)
    try:
        with patch('sqlite3.connect', side_effect=trace_connection) as opens:
            assert query().text == reference.text
    finally:
        if entry == 'context_engine':
            with store.lock(), store.context_engine() as held:
                held.db.set_trace_callback(None)
    print('one normal call (untimed): connects', opens.call_count,
          'CREATE TABLE IF NOT EXISTS', sum(s.lstrip().startswith('CREATE TABLE IF NOT EXISTS') for s in traced),
          'CREATE INDEX IF NOT EXISTS', sum(s.lstrip().startswith('CREATE INDEX IF NOT EXISTS') for s in traced),
          'table_info', sum('PRAGMA table_info(' in s for s in traced))
    def snapshot():
        with service.store.engine() as engine:
            schema = engine.db.execute('pragma schema_version').fetchone()[0]
            memories = tuple(tuple(r) for r in engine.db.execute('select id,revision from memories order by id'))
            receipts = engine.db.execute('select count(*) from my_receipts').fetchone()[0]
            return schema, memories, receipts
    before = snapshot()
    timings = {arm: [] for arm in ('normal','reopen','reuse')}
    calls = Counter()
    for order in permutations(timings):
        for arm in order:
            if entry == 'context_engine':
                # Avoid keeping another connection open during the reopen control.
                store.close_context_engine()
            with (service.store.engine() if arm == 'reuse' else nullcontext()) as held:
                factory = (lambda: nullcontext(held)) if arm == 'reuse' else (lambda: reopen_initialized(path))
                override = nullcontext() if arm == 'normal' else patch.object(store,entry,factory)
                with override:
                    for i in range(22):
                        observe = observer is not None and arm == 'normal' and i >= 2
                        if observe:
                            observer.begin()
                        t = perf_counter_ns()
                        result = query()
                        elapsed_ms = (perf_counter_ns()-t) / 1e6
                        if observe:
                            observer.end(t, elapsed_ms)
                        assert (result.text, result.count) == (reference.text, reference.count)
                        calls[arm] += 1
                        if i >= 2:
                            timings[arm].append(elapsed_ms)
    after = snapshot()
    assert before[:2] == after[:2] and after[2]-before[2] == sum(calls.values())
    for arm, ms in timings.items():
        print(f'{arm:6s} n={len(ms)} median={median(ms):.3f} ms p95={sorted(ms)[math.ceil(.95*len(ms))-1]:.3f} ms')
    print('unchanged schema and memory IDs/revisions; verified receipt delta',after[2]-before[2])
    phases = []
    original = getattr(store,entry)
    @contextmanager
    def observed():
        begin = perf_counter_ns()
        with original() as engine:
            ready = perf_counter_ns()
            yield engine
            returned = perf_counter_ns()
        phases.append([(ready-begin)/1e6, (returned-ready)/1e6, (perf_counter_ns()-returned)/1e6])
    with patch.object(store,entry,observed):
        for _ in range(42):
            assert query().text == reference.text
    print('separate normal-path trace (n=40), median ms [engine enter, service body, engine exit]:',
          [round(median(values),3) for values in zip(*phases[2:])])
    service.shutdown()
    return timings


if __name__ == '__main__':
    import argparse
    import json
    parser = argparse.ArgumentParser()
    parser.add_argument('--normal-samples', type=Path)
    args = parser.parse_args()
    with zipfile.ZipFile(ROOT/'src/moyuan_memory-2.4.7-py3-none-any.whl') as wheel:
        for file in ('service.py','storage.py','scripts/memory_engine.py','adapters/chat_path.py'):
            content = (Path(moyuan.__file__).parent/file).read_bytes().replace(b'\r\n',b'\n')
            print(file,'same as 2.4.7 wheel:',content == wheel.read('moyuan/'+file).replace(b'\r\n',b'\n'))
    print('sqlite',sqlite3.sqlite_version)
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
        measured = run(Path(tmp)/'probe.db')
    if args.normal_samples:
        args.normal_samples.write_text(json.dumps(measured['normal']), encoding='utf8')
