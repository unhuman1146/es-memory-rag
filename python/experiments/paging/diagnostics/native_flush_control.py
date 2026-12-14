"""An independent Windows-file control. Every measurement waits for a successful flush."""
import gzip
import json
import msvcrt
import os
import random
import struct
import tempfile
from contextlib import ExitStack
from time import perf_counter_ns as clock
from sample_flush_disk import disk_counter,differences,K
from context_tail_study import REPORT,TMP,stats


def measure():
    runs=[]
    with disk_counter() as read:
        for seed in range(12):
            data=[]
            with ExitStack() as st:
                files={name:st.enter_context(tempfile.TemporaryFile(dir=TMP,buffering=0)) for name in ('extend','reuse')}
                page=b'Z'*4096
                for key,f in files.items():
                    n=32+(128*4120 if key=='reuse' else 0)
                    assert f.write(b'X'*n)==n
                    assert K.FlushFileBuffers(msvcrt.get_osfhandle(f.fileno()))
                rand=random.Random(9053+seed)
                orders=[('extend','reuse'),('reuse','extend')]*256
                rand.shuffle(orders)
                for i,order in enumerate(orders):
                    for mode in order:
                        f=files[mode]
                        pos=32+4120*(i if mode=='extend' else i%128)
                        f.seek(pos)
                        head=struct.pack('<QQQ',i+1,seed,127)
                        h=msvcrt.get_osfhandle(f.fileno())
                        a=clock()
                        assert f.write(head)==24 and f.write(page)==4096
                        b=clock()
                        counter=read()
                        c=clock()
                        if not K.FlushFileBuffers(h):
                            raise OSError('file flush failed')
                        d=clock()
                        dev=differences(counter,read())
                        data.append([mode,(b-a)/1e6,(d-c)/1e6,dev['write_ms'],dev['idle_ms'],dev['writes'],dev['write_bytes']])
                for mode,f in files.items():
                    assert os.fstat(f.fileno()).st_size==32+4120*(512 if mode=='extend' else 128)
            runs.append(data)
    with gzip.open(REPORT/'context-p99-native-files.json.gz','wt',encoding='utf8',compresslevel=3) as f:
        json.dump(runs,f,separators=(',',':'))
    for mode in ('extend','reuse'):
        where=[r for run in runs for r in run if r[0]==mode]
        slow=[r for r in where if r[2]>10]
        print(mode,stats([r[2] for r in where]),'flush>10',len(slow),'examples',slow[:2])


if __name__=='__main__':
    measure()
