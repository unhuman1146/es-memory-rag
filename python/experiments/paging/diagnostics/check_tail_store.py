"""Small independent-process checks of on-disk layout, receipt states and WAL frames."""
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from moyuan import HumanMessage, MemoryService

NOW = 1780000000


def inspect(path, action):
    svc = MemoryService(path, clock=lambda:NOW)
    try:
        with closing(sqlite3.connect(path)) as audit:
            def rows():
                return [list(r) for r in audit.execute('SELECT id,owner,at,items,delivered FROM my_receipts ORDER BY id')]
            without_rowid = bool(audit.execute("PRAGMA table_list('my_receipts')").fetchone()[4])
            if action == 'seed':
                svc.ingest(HumanMessage('m1','scope','author','我住在泉州。',NOW-1))
                svc.drain()
                consumed = svc.context('scope','author','泉州',proactive=False)
                assert svc.delivered('scope','author',consumed.receipt,'old-transport')
                svc.context('scope','author','泉州',proactive=False)
                return dict(rows=rows(),wr=without_rowid)
            if action in ('upgrade','older-client'):
                assert audit.execute('PRAGMA integrity_check').fetchall() == [('ok',)]
                assert not audit.execute('PRAGMA foreign_key_check').fetchall()
                initial = rows()
                for rid,owner,at,items,consumed in initial:
                    assert not svc.delivered('scope','other',rid,'wrong')
                    assert svc.delivered('scope','author',rid,'confirm-'+rid) == (not consumed)
                    assert not svc.delivered('scope','author',rid,'again')
                result = svc.context('scope','author','泉州',proactive=False)
                assert result.count==1 and '泉州' in result.text
                return dict(initial=initial, rows=rows(), wr=without_rowid)
            assert action=='frames'
            svc.ingest(HumanMessage('m1','scope','author','我住在泉州。',NOW-1))
            svc.drain()
            reference = svc.context('scope','author','泉州',proactive=False)
            with svc.store.lock(), svc.store.context_engine() as engine:
                db = engine.db
                assert db.execute('PRAGMA journal_mode').fetchone()[0]=='wal' and db.execute('PRAGMA synchronous').fetchone()[0]==2
                assert db.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchone()[0] == 0
                pagesize = db.execute('PRAGMA page_size').fetchone()[0]
            wal = Path(str(path)+'-wal')
            deltas, previous = [], 0
            for _ in range(32):
                result = svc.context('scope','author','泉州',proactive=False)
                assert result.text == reference.text
                size = wal.stat().st_size
                count, rem = divmod(size-32, pagesize+24)
                assert rem==0 and count>previous
                deltas.append(count-previous)
                previous=count
            assert len(rows())==33
            return dict(frames=deltas,page_bytes=pagesize,wr=without_rowid)
    finally:
        svc.shutdown()


if __name__=='__main__':
    print(json.dumps(inspect(Path(sys.argv[2]),sys.argv[1])))
