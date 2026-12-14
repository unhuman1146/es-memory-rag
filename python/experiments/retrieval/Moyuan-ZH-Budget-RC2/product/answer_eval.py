"""Blind answer and empty-evidence controls through OpenCode HY4 Flash Free."""
import json
import os
import re
import shutil
import subprocess
import time
import urllib.error
from data import ROOT,TMP,LOG,save,read,readzip,sha,digest,normalized
from reader import ask,URL

MODEL='opencode/hy4-flash-free'

def plan():
    ranks=readzip(LOG/'rankings.json.gz')
    assert sha(LOG/'rankings.json.gz')==read(LOG/'committed.json')['sha']
    data=readzip(TMP/'inputs.json.gz')
    qs={q['id']:q for q in data['items']['test'] if q['src']=='world'}
    keys=readzip(TMP/'answers.json.gz');gold=readzip(TMP/'test-gold.json.gz')
    selected=set();tasks=[]
    for row in sorted((r for r in ranks if r['id'] in qs),key=lambda r:digest('answer-rc2-'+r['id'])):
        if row['group'] in selected:continue
        q=qs[row['id']];docs={d['id']:d['text'] for d in data['docs'][q['group']]}
        arms={}
        for tag in ('new','fixed16'):
            arms.setdefault(tuple(row[tag]['ids']),[]).append(tag)
        if re.search(r'密码|验证码|门禁|住址|身份证|社保|银行卡|病历|授权码|通行码|访问码|token|credential|password',q['query']+''.join(docs[i] for ids in arms for i in ids),re.I):continue
        if len(selected)<3:arms[()]=['empty']
        for ids,names in arms.items():
            tasks.append({'id':q['id'],'query':q['query'],'document_ids':list(ids),'text':[docs[i][:620] for i in ids],
                          'arms':names,'references':keys[q['id']],'gold':gold[q['id']]})
        selected.add(q['group'])
        if len(selected)==8:break
    save(LOG/'reader-inputs.json.gz',tasks)
    return tasks

def run_cli(exe,t):
    prompt='请按引文回答中文问题。只返回 JSON 对象。answer 为简短答案，cite 为从 1 起算的引文编号列表。证据不足时 answer 为空字符串，cite 为空列表。\n'+json.dumps({'问题':t['query'],'引文':t['text']},ensure_ascii=False)
    directory=TMP/'opencode';directory.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,OPENCODE_CONFIG_CONTENT=json.dumps({'model':MODEL,'permission':{'*':'deny'},'share':'disabled'}),
             OPENCODE_DISABLE_DEFAULT_PLUGINS='1',OPENCODE_DISABLE_AUTOUPDATE='1',OPENCODE_DISABLE_LSP_DOWNLOAD='1',OPENCODE_DISABLE_PROJECT_CONFIG='1')
    for k in ('XDG_CONFIG_HOME','XDG_CACHE_HOME','XDG_DATA_HOME','XDG_STATE_HOME','BUN_INSTALL_CACHE_DIR','BUN_TMPDIR'):
        d=directory/k;d.mkdir(exist_ok=True);env[k]=str(d)
    logs=directory/'XDG_DATA_HOME'/'opencode'/'log'
    offsets={p:p.stat().st_size for p in logs.glob('*.log')}
    proc=subprocess.Popen([exe,'run','--model',MODEL,'--format','json','--',prompt],cwd=directory,env=env,
                          stdout=subprocess.PIPE,stderr=subprocess.PIPE,encoding='utf8',errors='replace')
    start=time.monotonic()
    try:
        while True:
            try:
                stdout,stderr=proc.communicate(timeout=2)
                break
            except subprocess.TimeoutExpired:
                for p in logs.glob('*.log'):
                    with p.open('rb') as stream:
                        stream.seek(offsets.get(p,0));chunk=stream.read(300000);offsets[p]=stream.tell()
                    if b'Free usage limit reached' in chunk:
                        raise RuntimeError('OpenCode Free usage limit reached')
                if time.monotonic()-start>75:raise RuntimeError('OpenCode CLI timed out without a completed answer')
    finally:
        if proc.poll() is None:
            proc.terminate();proc.communicate(timeout=10)
    if 'Free usage limit reached' in stdout+stderr:raise RuntimeError('OpenCode Free usage limit reached')
    lines=[]
    for line in stdout.splitlines():
        try:e=json.loads(line)
        except ValueError:continue
        if e.get('type')=='error':
            err=e.get('error') or {};detail=err.get('data') or {}
            msg=detail.get('message') or err.get('message') or err.get('name') or 'OpenCode CLI error'
            raise RuntimeError(str(msg)[:200])
        if e.get('type')=='text':lines.append(e['part']['text'])
    if proc.returncode:
        plain=re.sub(r'\x1b\[[0-9;]*m','',stderr or stdout).strip()
        raise RuntimeError('OpenCode CLI exit '+str(proc.returncode)+': '+plain[:240])
    raw=''.join(lines).strip()
    if not raw:raise RuntimeError('OpenCode returned no completion')
    if raw.startswith(chr(96)*3):raw='\n'.join(raw.splitlines()[1:-1])
    return json.loads(raw)

def main():
    tasks=readzip(LOG/'reader-inputs.json.gz') if (LOG/'reader-inputs.json.gz').exists() else plan()
    exe=os.environ.get('MOYUAN_OPENCODE') or shutil.which('opencode')
    report={'model':MODEL,'transport':'OpenCode CLI' if exe else URL,'planned':len(tasks),'attempted':0,'valid':0,'errors':[],'outputs':[]}
    if exe:
        report['cli_binary']=os.path.basename(exe)
    for t in tasks:
        report['attempted']+=1
        try:
            out=run_cli(exe,t) if exe else ask(t['query'],t['text'])
            if not isinstance(out['answer'],str) or not isinstance(out['cite'],list) or any(type(x)!=int or not 1<=x<=len(t['text']) for x in out['cite']):raise ValueError('invalid answer')
            ids=[t['document_ids'][i-1] for i in out['cite']]
            report['outputs'].append({'id':t['id'],'arms':t['arms'],'answer':out['answer'],'cites':ids,'answer_exact':any(normalized(out['answer'])==normalized(str(v)) for v in t['references']),
                    'citation_recall':len(set(ids)&set(t['gold']))/len(t['gold']),'abstained':not out['answer'].strip() and not ids})
            report['valid']+=1
        except urllib.error.HTTPError as err:
            try:msg=json.loads(err.read(4096)).get('error',{}).get('message','')
            except (ValueError,AttributeError):msg=''
            report['errors'].append({'id':t['id'],'http':err.code,'message':msg[:300]});break
        except Exception as err:
            report['errors'].append({'id':t['id'],'type':type(err).__name__,'message':str(err)[:250]})
            if not isinstance(err,(ValueError,KeyError)):break
    dest=LOG/'reader.json'
    if dest.exists():dest=LOG/f'reader-{time.time_ns()}.json'
    save(dest,report)
    print('reader',report['valid'],report['attempted'],report['errors'][:1],flush=True)
if __name__=='__main__':main()
