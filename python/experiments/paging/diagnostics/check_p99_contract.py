"""Verify the API and receipt contract for each durability-preserving experiment."""
import hashlib
import io
import json
import re
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from context_tail_study import NEW,ROOT,TMP,REPORT,installation,execute
from p99_policies import policy


def child(mode):
    from moyuan import MemoryService,HumanMessage
    sys.path.insert(0,str(ROOT/'src'))
    import test_context_hotpath
    with policy(mode), tempfile.TemporaryDirectory(dir=TMP) as tmp:
        path=Path(tmp)/'authority.db'
        svc=MemoryService(path,clock=lambda:1780000000)
        try:
            svc.ingest(HumanMessage('m1','scope','author','我住在泉州。',1779999999))
            svc.drain()
            with svc.store.lock(),svc.store.context_engine() as e:
                flags=[e.db.execute('PRAGMA '+k).fetchone()[0] for k in ('journal_mode','synchronous','secure_delete','wal_autocheckpoint')]
            answer=svc.context('scope','author','泉州',proactive=False)
            assert flags[:3]==['wal',2,1] and answer.count==1
            outsider=svc.context('scope','outsider','泉州',proactive=False)
            assert outsider.count==0 and '泉州' not in outsider.text
            with closing(sqlite3.connect(path)) as audit:
                rid,items,used=audit.execute('SELECT id,items,delivered FROM my_receipts WHERE id=?',(answer.receipt,)).fetchone()
                assert len(json.loads(items))==1 and used==0
                assert not svc.delivered('scope','outsider',rid,'wrong')
                assert svc.delivered('scope','author',rid,'ok')
                assert not svc.delivered('scope','author',rid,'again')
                assert audit.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
        finally:
            svc.shutdown()
        out=io.StringIO()
        res=unittest.TextTestRunner(stream=out,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(test_context_hotpath))
        assert res.wasSuccessful(),out.getvalue()
    return dict(flags=flags,text_sha256=hashlib.sha256(answer.text.encode()).hexdigest(),hotpath_tests=res.testsRun)


if __name__=='__main__':
    if sys.argv[1:]:
        print(json.dumps(child(sys.argv[1])))
    else:
        with installation(NEW) as (env,tmp):
            modes={m:json.loads(execute([__file__,m],env)) for m in ('default','reserve','checkpoint8')}
            assert len({r['text_sha256'] for r in modes.values()})==1
            suites={}
            for f in [TMP/'check_legacy_erasure_fixture.py',ROOT/'src/test_context_connection_reuse.py',ROOT/'src/test_context_tail.py']:
                output=execute([str(f)],env).strip()
                assert output.endswith('OK')
                suites[f.stem]=int(re.search(r'Ran (\d+) tests?',output).group(1))
            result=dict(modes=modes,other_tests=suites)
            (REPORT/'context-p99-tests.json').write_text(json.dumps(result),encoding='utf8')
            print(result)
