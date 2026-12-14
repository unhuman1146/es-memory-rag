"""Retain disk counters before/after each real fsync in controlled disposable runs."""
import argparse
import gzip
import json
from collections import Counter
from statistics import median
from context_tail_study import NEW, TMP, REPORT, installation, execute, stats
from probe_win_sqlite_io import child
from sample_flush_disk import disk_counter


def save(path,obj):
    with gzip.open(path,'wt',encoding='utf8',compresslevel=3) as f:
        json.dump(obj,f,separators=(',',':'))


def read(path):
    with gzip.open(path,'rt',encoding='utf8') as f:
        return json.load(f)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--child',choices=['original','continuous'])
    p.add_argument('--rounds',type=int,default=24)
    p.add_argument('--checkpoint',type=int)
    p.add_argument('--output',required=True)
    a=p.parse_args()
    if a.child:
        with disk_counter() as read_disk:
            result=child(read_disk,a.child=='continuous',a.checkpoint)
        save(a.output,result)
        return
    runs=[]
    with installation(NEW) as (env,tmp):
        for i in range(a.rounds):
            mode=('original','continuous')[i%2]
            path=tmp/'win.json.gz'
            cmd=[__file__,'--child',mode,'--output',str(path)]
            if a.checkpoint is not None:
                cmd.extend(['--checkpoint',str(a.checkpoint)])
            execute(cmd,env)
            batch=read(path)
            batch['mode']=mode
            runs.append(batch)
            if (i+1)%6==0:
                print(i+1,'rounds; >10ms so far',sum(r['total']>10 for b in runs for r in b['samples']),flush=True)
    save(REPORT/a.output,runs)
    for mode in ('original','continuous'):
        rows=[s for b in runs if b['mode']==mode for s in b['samples']]
        slow=[r for r in rows if r['total']>10]
        print(mode,stats([r['total'] for r in rows]),'long',len(slow))
        for r in slow[:3]:
            print('  ',r)


if __name__=='__main__':
    main()
