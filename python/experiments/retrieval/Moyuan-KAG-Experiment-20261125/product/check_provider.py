"""Fail fast on an explicit provider quota response, preserving only a sanitized log."""
from pathlib import Path
import json
import os
import subprocess
import time
from experiment_common import LOG,TMP,write,read
from opencode_reader import settings,MODEL
def main():
    folder=settings()
    exe=TMP/'opencode.exe'
    before={p:p.stat().st_size for p in folder.glob('XDG_DATA_HOME/opencode/log/*.log')}
    q=read(TMP/'challenge-queries.json')['challenge-en-0'][0]
    ranks=read(LOG/'challenge-en-0-ranks.json')[0]
    docs={d['id']:d['text'] for d in read(TMP/'challenge-docs.json')[q['group']]}
    evidence=[docs[i] for i in ranks['arms']['kag']['ids']]
    prompt='Answer the following public synthetic question using only the supplied evidence. Give a short answer with evidence numbers. '+json.dumps({'question':q['query'],'evidence':evidence})
    cmd=[str(exe),'run','--model',MODEL,'--format','json','--',prompt]
    p=subprocess.Popen(cmd,cwd=folder,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    started=time.monotonic();reason='timeout';evidence=''
    try:
        while time.monotonic()-started<130:
            time.sleep(1)
            tail=''
            for path in folder.glob('XDG_DATA_HOME/opencode/log/*.log'):
                with path.open('rb') as stream:
                    stream.seek(before.get(path,0) if path.stat().st_size>=before.get(path,0) else 0)
                    tail+=stream.read().decode('utf-8','replace')
            if 'Free usage limit reached' in tail:
                reason='FreeUsageLimitError';evidence='OpenCode provider opencode/hy4-flash-free: Free usage limit reached';break
            if p.poll() is not None:
                stdout,stderr=p.communicate()
                events=[]
                for line in stdout.decode('utf8','replace').splitlines():
                    try:events.append(json.loads(line))
                    except ValueError:pass
                answer=''.join(e.get('part',{}).get('text','') for e in events if e.get('type')=='text').strip()
                if answer:reason='ok';evidence=answer[:700]
                elif 'Free usage limit reached' in stdout.decode('utf8','replace'):reason='FreeUsageLimitError'
                else:reason='no_confirmed_completion'
                break
    finally:
        if p.poll() is None:p.terminate()
        p.communicate(timeout=20)
    write(LOG/'provider-final.json',{'model':MODEL,'official_cli':'1.19.6','status':reason,'evidence':evidence,'question_id':q['id'],'seconds':round(time.monotonic()-started,2),
        'earlier_probe':'official CLI selected requested model and logged Free usage limit reached; standard HTTP endpoint also returned 429'})
    print(reason)
if __name__=='__main__':main()

