"""Run the package's unchanged legacy tests with a clock matching their input events."""
import hashlib
import hmac
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from moyuan import MemoryService
from moyuan.contracts import stable_id
from moyuan.scripts.memory_engine import load_config, local_day

TESTS = Path.home()/'Desktop/四方案实测版/申报书生成脚本/evidence/02-tests'
sys.path.insert(0, str(TESTS))
import test_v247_fixes as suite


def run_clocked():
    def fixed(*args, **kwargs):
        return MemoryService(*args, clock=lambda: 201, **kwargs)
    with patch.object(suite, 'MemoryService', fixed):
        return unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(suite)).wasSuccessful()


def replay():
    now = 1780000000
    cfg = load_config()
    original = stable_id(stable_id('dm', 'u', 'one'), 0)
    unrelated = stable_id(stable_id('dm', 'other', 'two'), 0)
    message = f"{local_day(now,cfg)}|{unrelated}".encode()
    # Pick a legal fixture seed which triggers the normal nightly lottery on
    # the unrelated 1970 record. Preserve the engine's actual policy and code.
    for i in range(1000):
        seed = hashlib.sha256(f'erasure-fixture-{i}'.encode()).digest()
        draw = (int.from_bytes(hmac.digest(seed,message,'sha256')[:8],'big') >> 11)/2**53
        if draw < cfg['delete_probability_per_day']:
            break
    else:
        raise AssertionError('no matching test seed')
    mids = []
    def fixture(*args, **kwargs):
        svc = MemoryService(*args, clock=lambda: now, **kwargs)
        with svc.store.engine() as engine, engine.db:
            engine.db.execute("UPDATE meta SET value=? WHERE key='lottery_seed'", (seed.hex(),))
        return svc
    make = MemoryService._make_adapter
    def observe(service, engine):
        adapter = make(service, engine)
        delete = getattr(adapter, 'delete', None)
        if delete is not None:
            def track(mid):
                mids.append(mid)
                return delete(mid)
            adapter.delete = track
        return adapter
    with patch.object(suite,'MemoryService',fixture), patch.object(MemoryService,'_make_adapter',observe):
        result = unittest.TestResult()
        suite.ErasureTests('test_retry_needs_original_backend_and_does_not_stall_other_jobs').run(result)
    assert len(result.failures) == 1 and not result.errors and '2 != 1' in result.failures[0][1], result.errors
    assert mids == [original, unrelated], mids
    print(json.dumps(dict(delete_calls=len(mids), different_memories=len(set(mids)), draw=draw,
                          policy=cfg['delete_probability_per_day'], unrelated_nightly_delete=True)))


if __name__ == '__main__':
    if sys.argv[1:] == ['--replay']:
        replay()
    else:
        sys.exit(0 if run_clocked() else 1)
