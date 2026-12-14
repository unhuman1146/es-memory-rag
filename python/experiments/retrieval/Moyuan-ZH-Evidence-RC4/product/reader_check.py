"""Evaluate only public held-out conversations using the specified OpenCode reader."""
import os
import importlib.util
from pathlib import Path
import re
import time
from support import ROOT,LOG,TMP,RC2,read,readzip,save,sha,digest
source=RC2/'product/answer_eval.py'
assert sha(source)==read(RC2/'SHA256SUMS.json')['product/answer_eval.py']
spec=importlib.util.spec_from_file_location('rc2_verified_opencode_reader',source)
previous=importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)

def prepare():
    assert sha(LOG/'rankings.gz')==read(LOG/'committed.json')['sha']
    data=readzip(TMP/'local-input.gz');qs={q['id']:q for q in data['test'] if q['source']=='locomo' and q['kind']=='undated'}
    rows=sorted((r for r in readzip(LOG/'rankings.gz') if r['id'] in qs),key=lambda r:digest('rc4-answer:'+r['id']))
    answers=readzip(TMP/'answers.gz');gold=readzip(TMP/'local-gold.gz');seen=set();tasks=[]
    for r in rows:
        q=qs[r['id']];g=q['group']
        if g in seen:continue
        docs={d['id']:d['text'] for d in data['corpus'][g]};rankings={}
        for a in ('token','pool16'):
            rankings.setdefault(tuple(r[a]['ids']),[]).append(a)
        if re.search(r'密码|验证码|银行卡|病历|身份证|社保|住址|访问码|password|credential',q['query']+''.join(docs[k] for ids in rankings for k in ids),re.I):continue
        if len(seen)<2:rankings[()]=['empty']
        for ids,arms in rankings.items():
            tasks.append({'id':q['id'],'query':q['query'],'document_ids':list(ids),'text':[docs[i][:620] for i in ids],
                    'arms':arms,'references':[answers[q['id']]],'gold':gold[q['id']]})
        seen.add(g)
        if len(seen)==6:break
    assert len(seen)>=3
    save(LOG/'reader-inputs.json.gz',tasks)

def main():
    previous.ROOT,previous.TMP,previous.LOG=ROOT,TMP,LOG
    if not (LOG/'reader-inputs.json.gz').exists():prepare()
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
