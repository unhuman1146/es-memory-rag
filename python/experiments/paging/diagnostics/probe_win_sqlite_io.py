"""Time the real Win32 calls made by SQLite in a disposable, single-threaded Python process."""
import ctypes as C
import csv
import io
import json
import sqlite3
import sys
import tempfile
from collections import Counter
from contextlib import ExitStack, contextmanager, redirect_stdout
from itertools import groupby
from pathlib import Path
from time import perf_counter_ns as clock
from unittest.mock import patch

from context_tail_study import OLD, NEW, ROOT, TMP, REPORT, installation, execute, stats

P = C.c_void_p
I = C.c_int
D = C.c_uint32
S = C.c_char_p
KERNEL = C.WinDLL('kernel32',use_last_error=True)
KERNEL.GetModuleHandleW.argtypes = [C.c_wchar_p]
KERNEL.GetModuleHandleW.restype = P
KERNEL.GetFinalPathNameByHandleW.argtypes = [P,C.c_wchar_p,D,D]
KERNEL.GetFinalPathNameByHandleW.restype = D


class VFS(C.Structure):
    _fields_ = [('version',I),('file_bytes',I),('maxpath',I),('next_vfs',P),('name',S),('app',P)] + [
        (name,P) for name in ('open','delete','access','fullpath','dlopen','dlerror','dlsym','dlclose','random',
                              'sleep','now','lasterr','now64','setcall','getcall','nextcall')]


def win_vfs():
    handle = KERNEL.GetModuleHandleW('sqlite3.dll')
    assert handle, 'the Python SQLite DLL has not been loaded'
    sqlite = C.CDLL('sqlite3.dll',handle=handle)
    sqlite.sqlite3_libversion.restype = S
    assert sqlite.sqlite3_libversion().decode()==sqlite3.sqlite_version
    sqlite.sqlite3_vfs_find.argtypes = [S]
    sqlite.sqlite3_vfs_find.restype = P
    addr = sqlite.sqlite3_vfs_find(None)
    vfs = VFS.from_address(addr)
    assert vfs.version>=3 and vfs.name.startswith(b'win32') and vfs.nextcall and vfs.setcall and vfs.getcall
    nextcall = C.CFUNCTYPE(S,P,S)(vfs.nextcall)
    names=[]
    k=None
    while (k:=nextcall(addr,k)):
        names.append(k.decode())
    return addr,vfs,names


def label(handle):
    if not handle:
        return ''
    buf=C.create_unicode_buffer(1024)
    n=KERNEL.GetFinalPathNameByHandleW(handle,buf,len(buf),0)
    if not 0<n<len(buf):
        return 'unknown'
    return {'probe.db':'db','probe.db-wal':'wal','probe.db-shm':'shm'}.get(Path(buf.value).name,'other')


# All instrumentation is restricted to SQLite's documented VFS system-call
# interface. Original functions are called exactly once with the same arguments.
WINAPI = {
    'FlushFileBuffers': (I,[P]),
    'WriteFile': (I,[P,P,D,P,P]),
    'ReadFile': (I,[P,P,D,P,P]),
    'GetOverlappedResult': (I,[P,P,P,I]),
    'LockFileEx': (I,[P,D,D,D,D,P]),
    'UnlockFileEx': (I,[P,D,D,D,P]),
    'LockFile': (I,[P,D,D,D,D]),
    'UnlockFile': (I,[P,D,D,D,D]),
    'SetEndOfFile': (I,[P]),
    'SetFilePointerEx': (I,[P,C.c_int64,P,D]),
    'SetFilePointer': (D,[P,C.c_int32,P,D]),
    'Sleep': (None,[D]),
    'WaitForSingleObject': (D,[P,D]),
    'WaitForSingleObjectEx': (D,[P,D,I]),
    'FlushViewOfFile': (I,[P,C.c_size_t]),
}


class Calls:
    active=False
    def __init__(self, disk=None):
        self.samples=[]
        self.calls=[]
        self.disk=disk
        self.path=None

    def begin(self):
        self.calls=[]
        self.disk_samples=[]
        if self.disk:
            self.wal_before=self.path.stat().st_size
        self.commit=self.commit_end=self.commits=0
        self.active=True

    def end(self,start,total):
        self.active=False
        assert self.commits==1 and start<=self.commit<self.commit_end<=start+round(total*1e6)
        names={h:label(h) for _,h,*_ in self.calls}
        detail=[]
        aggregate=Counter()
        multiplicity=Counter()
        for name,h,at,duration,size,error in self.calls:
            if self.commit<=at and at+duration<=self.commit_end:
                key=(names[h]+'.' if names[h] else '')+name
                aggregate[key]+=duration
                multiplicity[key]+=1
                if duration>500000 or error:
                    detail.append([key,round((at-start)/1e6,4),round(duration/1e6,4),size,error])
        # A real FULL commit must synchronize this database's WAL.
        assert multiplicity['wal.FlushFileBuffers']>=1, dict(multiplicity)
        self.samples.append(dict(total=total,commit=(self.commit_end-self.commit)/1e6,
            times={k:round(v/1e6,5) for k,v in aggregate.items()},counts=dict(multiplicity),detail=detail))
        if self.disk:
            self.samples[-1].update(disk=self.disk_samples,wal_growth=self.path.stat().st_size-self.wal_before,
                                    wal_bytes=sum(size for name,h,at,duration,size,error in self.calls
                                                  if 'WriteFile'==name and names[h]=='wal' and self.commit<=at<self.commit_end))

    @contextmanager
    def watch(self):
        addr,vfs,names=win_vfs()
        getcall=C.CFUNCTYPE(P,P,S)(vfs.getcall)
        setcall=C.CFUNCTYPE(I,P,S,P)(vfs.setcall)
        with ExitStack() as cleanup:
            for name,(ret,args) in WINAPI.items():
                if name not in names:
                    continue
                key=name.encode()
                existing=getcall(addr,key)
                assert existing
                signature=C.WINFUNCTYPE(ret,*args,use_last_error=True)
                original=signature(existing)
                def traced(*a,_name=name,_fn=original):
                    if not self.active:
                        return _fn(*a)
                    previous=C.get_last_error()
                    physical = self.disk and _name=='FlushFileBuffers' and self.commit
                    if physical:
                        before=self.disk()
                    start=clock()
                    C.set_last_error(previous)
                    result=_fn(*a)
                    error=C.get_last_error()
                    elapsed=clock()-start
                    if physical:
                        from sample_flush_disk import differences
                        self.disk_samples.append(differences(before,self.disk()))
                    handle=None if _name in ('Sleep','WaitForSingleObject','WaitForSingleObjectEx','FlushViewOfFile') else a[0]
                    size=(a[2] if _name in ('ReadFile','WriteFile') else a[0] if _name=='Sleep' else 0)
                    failed=(result==0 if _name not in ('Sleep','SetFilePointer','WaitForSingleObject','WaitForSingleObjectEx') else False)
                    self.calls.append((_name,handle,start,elapsed,size,error if failed else 0))
                    C.set_last_error(error)
                    return result
                callback=signature(traced)
                assert setcall(addr,key,C.cast(callback,P))==0
                def restore(key=key,existing=existing,keep=callback):
                    assert setcall(addr,key,existing)==0
                cleanup.callback(restore)
            yield names


def child(disk=None, continuous=False, checkpoint=None):
    from context_sqlite_probe import run
    log=Calls(disk)
    class Connection(sqlite3.Connection):
        def __exit__(self,*exc):
            if not log.active or not self.in_transaction:
                return super().__exit__(*exc)
            log.commit=clock()
            log.commits+=1
            try:
                return super().__exit__(*exc)
            finally:
                log.commit_end=clock()
    connect=sqlite3.connect
    with tempfile.TemporaryDirectory(dir=TMP) as tmp, log.watch() as names:
        path=Path(tmp)/'probe.db'
        log.path=Path(str(path)+'-wal')
        def monitored_connect(*a,**kw):
            db=connect(*a,factory=Connection,**kw)
            if checkpoint is not None:
                db.execute(f'PRAGMA wal_autocheckpoint={int(checkpoint)}')
            return db
        with patch('sqlite3.connect',monitored_connect), redirect_stdout(io.StringIO()) as out:
            if not continuous:
                data=run(path,observer=log)
                assert 'verified receipt delta 396' in out.getvalue() and data['normal']==[s['total'] for s in log.samples]
            else:
                from moyuan import HumanMessage,MemoryService
                now=1780000000
                service=MemoryService(path,clock=lambda:now)
                try:
                    service.ingest(HumanMessage('m1','scope','author','我住在泉州。',now-1))
                    service.drain()
                    def query():
                        return service.context('scope','author','泉州',proactive=False)
                    reference=query()
                    with service.store.lock(),service.store.context_engine() as engine:
                        assert engine.db.execute('PRAGMA synchronous').fetchone()[0]==2
                        assert engine.db.execute('PRAGMA journal_mode').fetchone()[0]=='wal'
                    assert reference.count==1
                    for i in range(384):
                        log.begin()
                        begin=clock()
                        result=query()
                        log.end(begin,(clock()-begin)/1e6)
                        assert result.text==reference.text and result.count==1
                    audit=connect(path)
                    try:
                        assert audit.execute('SELECT count(*),count(distinct id) FROM my_receipts').fetchone()==(385,385)
                    finally:
                        audit.close()
                finally:
                    service.shutdown()
    return dict(samples=log.samples,calls=sorted(set(names)&set(WINAPI)),sqlite=sqlite3.sqlite_version)


def old_22():
    old=json.loads((REPORT/'context-tail-verification.json').read_text(encoding='utf8'))
    rows=[]
    nth=0
    for i,run in enumerate(old['runs'],1):
        if run['version']!=NEW:
            continue
        nth+=1
        for j,t in enumerate(run['samples']):
            if t>10:
                rows.append(dict(batch=run['batch'],schedule=i,process=nth,sample=j+1,block=j//20+1,
                                 within_block=j%20+1,total_ms=t))
    assert len(rows)==22
    with (REPORT/'context-p99-original-22.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    for k,g in groupby(rows,key=lambda r:(r['process'],r['block'])):
        print('historical',k,[(r['within_block'],r['total_ms']) for r in g])


if __name__=='__main__':
    if sys.argv[1:]==['--list']:
        print(sqlite3.sqlite_version,win_vfs()[1].name,win_vfs()[2])
        old_22()
    elif sys.argv[1:]==['--child']:
        print(json.dumps(child(),separators=(',',':')))
    else:
        trials=int(sys.argv[1]) if len(sys.argv)>1 else 12
        version=sys.argv[2] if len(sys.argv)>2 else NEW
        runs=[]
        with installation(version) as (env,tmp):
            for i in range(trials):
                runs.append(json.loads(execute([__file__,'--child'],env)))
                a=runs[-1]['samples']
                print(i+1,stats([r['total'] for r in a]),flush=True)
        (REPORT/f'context-p99-win-io-{version}.json').write_text(json.dumps(runs,separators=(',',':')),encoding='utf8')
        slow=[s for r in runs for s in r['samples'] if s['total']>10]
        print('long',len(slow),'examples',[(s['total'],s['detail']) for s in slow[:4]])
