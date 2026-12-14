"""Evaluate only public held-out conversations using the specified OpenCode reader."""
import os
import importlib.util
from pathlib import Path
import re
import time
from env7 import ROOT,LOG,TMP,RC2,read,readzip,save,sha,digest
source=RC2/'product/answer_eval.py'
assert sha(source)==read(RC2/'SHA256SUMS.json')['product/answer_eval.py']
spec=importlib.util.spec_from_file_location('rc2_verified_opencode_reader',source)
previous=importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)

def main():
    previous.ROOT,previous.TMP,previous.LOG=ROOT,TMP,LOG
    assert (LOG/'reader-inputs.json.gz').exists() and sha(LOG/'rankings.gz')==read(LOG/'committed.json')['sha']
    exe=Path('D:/软件/MiniMax Design/current/resources/opencode/opencode.exe')
    if exe.is_file():os.environ['MOYUAN_OPENCODE']=str(exe)
    before=set(LOG.glob('reader*.json'));previous.main()
    new=next(iter(set(LOG.glob('reader*.json'))-before));a=read(new)
    if a['valid']==0 and a['errors'] and a['transport']=='OpenCode CLI' and 'usage limit' not in str(a['errors']).lower():
        os.environ.pop('MOYUAN_OPENCODE',None)
        if not previous.shutil.which('opencode'):previous.main()
    outputs=[p for p in LOG.glob('reader*.json') if p.name=='reader.json' or re.fullmatch(r'reader-\d+\.json',p.name)]
    reports=[read(p) for p in outputs]
    target=LOG/'reader-status.json' if not (LOG/'reader-status.json').exists() else LOG/f'reader-status-{time.time_ns()}.json'
    save(target,{'model':previous.MODEL,'planned':a['planned'],'attempts':sum(v['attempted'] for v in reports),'best_valid':max(v['valid'] for v in reports),
        'transports':[v['transport'] for v in reports],'errors':[e for v in reports for e in v['errors']],'logs':[p.name for p in outputs]})
if __name__=='__main__':main()
