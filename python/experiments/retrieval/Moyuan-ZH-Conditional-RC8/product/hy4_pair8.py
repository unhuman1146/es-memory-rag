"""Compare two public evidence sets on the real OpenCode model with one blocking request at a time."""
from env8 import *
import os,re,subprocess,shutil
MODEL='opencode/hy4-flash-free'
def invoke(exe,t,env,cwd):
    prompt='仅依照引文回答中文问题。返回 JSON 对象 {"answer":"简短答案","cite":[从1开始的引文编号]}。证据不足时使用空字符串和空数组。\n'+json.dumps({'问题':t['query'],'引文':t['text']},ensure_ascii=False)
    logs=cwd/'data/opencode/log';offset={p:p.stat().st_size for p in logs.glob('*.log')}
    try:
        proc=subprocess.run([exe,'run','--pure','--format','json','--title','公开语料记忆评测','--model',MODEL,'--',prompt],cwd=cwd,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,encoding='utf8',errors='replace',timeout=90)
    except subprocess.TimeoutExpired:return None,'timeout'
    events=[]
    for line in proc.stdout.splitlines():
        try:events.append(json.loads(line))
        except ValueError:continue
    raw=''.join(e.get('part',{}).get('text','') for e in events if isinstance(e,dict) and e.get('type')=='text').strip()
    if raw.startswith(chr(96)*3):raw='\n'.join(raw.splitlines()[1:-1])
    try:out=json.loads(raw)
    except ValueError:out=None
    if isinstance(out,dict) and isinstance(out.get('answer'),str) and isinstance(out.get('cite'),list) and all(type(i) is int and 1<=i<=len(t['text']) for i in out['cite']):return out,None
    diag=proc.stdout+'\n'+proc.stderr
    for path in logs.glob('*.log'):
        with path.open('rb') as f:
            f.seek(offset.get(path,0));diag+='\n'+f.read(500000).decode('utf8','replace')
    lo=diag.casefold()
    for tokens,label in ((('free usage limit reached','quota exceeded','insufficient_quota'),'free_quota_exhausted'),(('concurrency','concurrent request','too many requests','rate limit'),'rate_limited'),(('forbidden',),'forbidden'),(('unexpected server error','server error'),'server_error'),(('provider model not found','modelnotfound'),'model_unavailable'),(('invalid config','configuration is invalid'),'configuration_error')):
        if any(v in lo for v in tokens):return None,label
    codes=re.findall(r'\b(?:http(?:/\d(?:\.\d)?)?\s+|status(?:code|_code)?[\s"\x27:=]+)(403|429|502|503)\b',lo)
    if codes:return None,{'403':'forbidden','429':'rate_limited','502':'server_error','503':'server_error'}[codes[-1]]
    return None,'invalid_answer' if raw else 'no_completion'
def main():
    tasks=readzip(LOG/'reader-inputs.json.gz');assert sha(LOG/'rankings.gz')==read(LOG/'committed.json')['sha']
    exe=shutil.which('opencode') or 'D:/软件/MiniMax Design/current/resources/opencode/opencode.exe';assert Path(exe).is_file()
    cwd=TMP/'hy4-reader';cwd.mkdir(exist_ok=True);env=dict(os.environ)
    for k,v in {'XDG_CONFIG_HOME':'config','XDG_DATA_HOME':'data','XDG_STATE_HOME':'state','XDG_CACHE_HOME':'cache','BUN_TMPDIR':'bun-tmp','BUN_INSTALL_CACHE_DIR':'bun-cache'}.items():
        p=cwd/v;p.mkdir(exist_ok=True);env[k]=str(p)
    env.update(OPENCODE_DISABLE_AUTOUPDATE='1',OPENCODE_DISABLE_DEFAULT_PLUGINS='1',OPENCODE_DISABLE_LSP_DOWNLOAD='1',OPENCODE_DISABLE_PROJECT_CONFIG='1',
               OPENCODE_CONFIG_CONTENT=json.dumps({'model':MODEL,'small_model':MODEL,'permission':{'*':'deny'},'share':'disabled','agent':{'title':{'disable':True},'summary':{'disable':True}},'compaction':{'auto':False}}))
    calls=[];success={};stop=None
    for j in range(0,len(tasks),2):
        pair=tasks[j:j+2];assert len(pair)==2 and pair[0]['id']==pair[1]['id'] and {t['arm'] for t in pair}=={'token','pool16'}
        for t in pair:
            for attempt in range(2):
                if calls:time.sleep(3 if attempt else 1)
                start=time.time();out,err=invoke(exe,t,env,cwd);end=time.time();assert not calls or start>=calls[-1]['end']
                item={'id':t['id'],'arm':t['arm'],'start':start,'end':end,'status':err or 'ok'}
                if out:
                    cites={t['document_ids'][i-1] for i in out['cite']}
                    item.update(answer=out['answer'],cites=sorted(cites),exact=any(normalized(out['answer'])==normalized(str(v)) for v in t['references']),citation_recall=len(cites&set(t['gold']))/len(t['gold']))
                    success[t['id'],t['arm']]=item
                calls.append(item)
                if err in ('free_quota_exhausted','forbidden','model_unavailable','configuration_error'):stop=err
                if out or stop or err not in ('rate_limited','invalid_answer','timeout'):break
            if stop:break
        if stop:break
        if not any((t['id'],t['arm']) in success for t in pair):
            stop='neither_arm_completed';break
    complete=sorted({q for q,_ in success if (q,'token') in success and (q,'pool16') in success})
    metrics={a:{k:sum(success[q,a][k] for q in complete)/len(complete) for k in ('exact','citation_recall')} for a in ('token','pool16')} if complete else {}
    save(LOG/'reader.json',{'model':MODEL,'client':str(exe),'serial':True,'max_in_flight':1,'planned_pairs':len(tasks)//2,'attempts':len(calls),'valid':len(success),'complete_pairs':len(complete),'metrics':metrics,'stop':stop,'calls':calls})
    print(len(complete),'paired answers',stop,flush=True)
if __name__=='__main__':main()

