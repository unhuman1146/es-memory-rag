"""Two preordered, uninstrumented 720-call batches per wheel, plus correctness and attribution."""
import hashlib
import json
import sqlite3
import sys
from pathlib import Path
from context_tail_study import NEW, OLD, ORDER, ROOT, TMP, REPORT, execute, installation, stats

VERSIONS = (OLD,NEW)


def verify():
    tests, rows, profiles, frames, multi = {},[],{},{},[]
    with installation(OLD) as old, installation(NEW) as new:
        environments = (old, new)
        for v,(env,tmp) in zip(VERSIONS,environments):
            demo = json.loads(execute(['-m','moyuan','demo'],env))
            assert demo['status']['version']==v and demo['owner_context']!=demo['other_context']
            frames[v] = json.loads(execute([str(TMP/'check_tail_store.py'),'frames',str(tmp/'frames.db')],env))
            filename = tmp/'phase.json'
            execute([str(ROOT/'src/profile_context_phases.py'),'--json',str(filename)],env)
            profiles[v] = json.loads(filename.read_text())
            assert all(profiles[v]['sql'][op]==1 for op in ('INSERT','DELETE','COMMIT'))
        assert profiles[OLD]['hits']==profiles[NEW]['hits']==1
        assert profiles[OLD]['text_sha256']==profiles[NEW]['text_sha256'] and profiles[OLD]['calls']==profiles[NEW]['calls']
        for name, path in (('legacy',TMP/'check_legacy_erasure_fixture.py'),('connections',ROOT/'src/test_context_connection_reuse.py'),
                           ('context',ROOT/'src/test_context_hotpath.py'),('tail',ROOT/'src/test_context_tail.py')):
            tests[name] = execute([str(path)],new[0]).strip()
            assert tests[name].endswith('OK')
        ledger = str(new[1]/'upgrade.db')
        cross = {}
        for env,action in ((old[0],'seed'),(new[0],'upgrade'),(old[0],'older-client')):
            cross[action] = json.loads(execute([str(TMP/'check_tail_store.py'),action,ledger],env))
        assert not cross['seed']['wr'] and cross['upgrade']['wr'] and cross['older-client']['wr']
        assert cross['seed']['rows']==cross['upgrade']['initial'] and cross['upgrade']['rows']==cross['older-client']['initial']
        for batch,order in enumerate((ORDER,tuple(1-i for i in ORDER)),1):
            for seq in order:
                env,tmp = environments[seq]
                destination = tmp/'samples.json'
                output = execute([str(TMP/'context_sqlite_probe.py'),'--normal-samples',str(destination)],env)
                assert 'verified receipt delta 396' in output and 'connects 0 CREATE TABLE IF NOT EXISTS 0 CREATE INDEX IF NOT EXISTS 0 table_info 0' in output
                samples = json.loads(destination.read_text())
                assert len(samples)==120
                rows.append(dict(batch=batch,version=VERSIONS[seq],samples=samples))
            for v in VERSIONS:
                print('batch',batch,v,stats([x for r in rows if r['batch']==batch and r['version']==v for x in r['samples']]),flush=True)
        for seq in (0,1,1,0,0,1):
            env,tmp = environments[seq]
            raw = json.loads(execute([str(TMP/'verify_context_hotpath.py'),'--several-hits'],env))
            multi.append(dict(version=VERSIONS[seq],**raw))
        assert len({(r['hits'],r['text']) for r in multi})==1
        new_trace = []
        for _ in range(6):
            destination = new[1]/'trace.json'
            execute([str(TMP/'profile_context_tail.py'),str(destination)],new[0])
            new_trace.append(json.loads(destination.read_text()))
    hashes = {v:hashlib.sha256((ROOT/'src'/f'moyuan_memory-{v}-py3-none-any.whl').read_bytes()).hexdigest() for v in VERSIONS}
    result = dict(python=sys.version.split()[0],sqlite=sqlite3.sqlite_version,hashes=hashes,
                  runs=rows,tests=tests,frames=frames,profiles=profiles,cross_version=cross,multiple=multi)
    (REPORT/'context-tail-verification.json').write_text(json.dumps(result,ensure_ascii=False,separators=(',',':')),encoding='utf8')
    (REPORT/'context-tail-new-replay.json').write_text(json.dumps(new_trace,separators=(',',':')),encoding='utf8')
    for v in VERSIONS:
        print('all',v,stats([x for r in rows if r['version']==v for x in r['samples']]),'frames',frames[v]['frames'])


if __name__=='__main__':
    verify()
