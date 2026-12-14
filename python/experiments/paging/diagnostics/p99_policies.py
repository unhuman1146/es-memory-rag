"""Durability-preserving controls for disposable fixtures. No production configuration changes."""
import ctypes as C
import msvcrt
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch


class Standard(C.Structure):
    _fields_=[('allocation',C.c_int64),('end',C.c_int64),('links',C.c_uint32),
              ('delete_pending',C.c_ubyte),('directory',C.c_ubyte)]


K=C.WinDLL('kernel32',use_last_error=True)
K.GetFileInformationByHandleEx.argtypes=[C.c_void_p,C.c_int,C.c_void_p,C.c_uint32]
K.SetFileInformationByHandle.argtypes=[C.c_void_p,C.c_int,C.c_void_p,C.c_uint32]
RESERVE=2*1024*1024


def file_size(handle):
    std=Standard()
    if not K.GetFileInformationByHandleEx(handle,1,C.byref(std),C.sizeof(std)):
        raise C.WinError(C.get_last_error())
    return std.allocation,std.end


def reserve(handle):
    alloc,eof=file_size(handle)
    if max(alloc,eof)>=RESERVE:
        return None
    desired=C.c_int64(RESERVE)
    if not K.SetFileInformationByHandle(handle,5,C.byref(desired),C.sizeof(desired)):
        raise C.WinError(C.get_last_error())
    new,eof_after=file_size(handle)
    assert eof==eof_after and new>=RESERVE
    return [alloc,eof,new,eof_after]


@contextmanager
def policy(mode):
    from moyuan.storage import ServiceEngine, Store
    if mode=='default':
        yield []
    elif mode=='checkpoint8':
        original=Store._open_engine
        def opened(*args,**kw):
            engine=original(*args,**kw)
            assert engine.db.execute('PRAGMA wal_autocheckpoint=8').fetchone()[0]==8
            return engine
        with patch.object(Store,'_open_engine',opened):
            yield []
    elif mode=='reserve':
        original=ServiceEngine.local_context_transaction
        proofs=[]
        @contextmanager
        def sized(engine):
            with original(engine):
                if not getattr(engine,'_p99_trial_reserved',False):
                    # BEGIN IMMEDIATE already owns the WAL write lock. Only raise the
                    # NTFS allocation size of this synthetic file; never change EOF.
                    main_path=engine.db.execute('PRAGMA database_list').fetchone()[2]
                    with open(main_path+'-wal','r+b',buffering=0) as f:
                        before_after=reserve(msvcrt.get_osfhandle(f.fileno()))
                    if before_after:
                        proofs.append(before_after)
                    engine._p99_trial_reserved=True
                yield
        with patch.object(ServiceEngine,'local_context_transaction',sized):
            yield proofs
    else:
        raise ValueError(mode)
