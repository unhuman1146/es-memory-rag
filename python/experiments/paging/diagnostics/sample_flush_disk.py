"""Read-only physical-disk counters around a real WAL flush, plus a disposable file control."""
import ctypes as C
import json
import msvcrt
import os
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter_ns as clock

K=C.WinDLL('kernel32',use_last_error=True)
P,D,S,I64=C.c_void_p,C.c_uint32,C.c_wchar_p,C.c_int64
K.CreateFileW.argtypes=[S,D,D,P,D,D,P]
K.CreateFileW.restype=P
K.DeviceIoControl.argtypes=[P,D,P,D,P,D,C.POINTER(D),P]
K.DeviceIoControl.restype=C.c_int
K.CloseHandle.argtypes=[P]
K.CloseHandle.restype=C.c_int
K.FlushFileBuffers.argtypes=[P]
K.FlushFileBuffers.restype=C.c_int


class Perf(C.Structure):
    _fields_=[(n,I64) for n in ('read_bytes','write_bytes','read_time','write_time','idle_time')]+[
        (n,D) for n in ('reads','writes','queue','splits')]+[('at',I64),('device',D),('manager',C.c_wchar*8)]


@contextmanager
def disk_counter():
    # Zero desired access. This handle only queries counters, never file or device contents.
    handle=K.CreateFileW(r'\\.\PhysicalDrive0',0,7,None,3,0,None)
    if handle==P(-1).value:
        raise C.WinError(C.get_last_error())
    try:
        def read():
            result,returned=Perf(),D()
            if not K.DeviceIoControl(handle,0x70020,None,0,C.byref(result),C.sizeof(result),C.byref(returned),None):
                raise C.WinError(C.get_last_error())
            return result
        yield read
    finally:
        K.CloseHandle(handle)


def differences(a,b):
    return dict(device=b.device,reads=b.reads-a.reads,writes=b.writes-a.writes,read_bytes=b.read_bytes-a.read_bytes,
                write_bytes=b.write_bytes-a.write_bytes,read_ms=(b.read_time-a.read_time)/10000,
                write_ms=(b.write_time-a.write_time)/10000,idle_ms=(b.idle_time-a.idle_time)/10000,
                queue_before=a.queue,queue_after=b.queue)


if __name__=='__main__':
    with disk_counter() as read:
        a=read()
        with tempfile.TemporaryFile(dir=Path(__file__).parent) as test:
            test.write(b'x'*4096)
            test.flush()
            assert K.FlushFileBuffers(msvcrt.get_osfhandle(test.fileno()))
        b=read()
        print(a.manager,differences(a,b))
