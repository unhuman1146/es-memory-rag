"""Use the official OpenCode CLI in an isolated, tool-denied reader session."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from experiment_common import TMP, LOG, environment

MODEL = 'opencode/hy4-flash-free'
def settings():
    environment()
    folder=TMP/'opencode'
    folder.mkdir(exist_ok=True)
    for k in ('XDG_CONFIG_HOME','XDG_CACHE_HOME','XDG_DATA_HOME','XDG_STATE_HOME','BUN_INSTALL_CACHE_DIR','BUN_TMPDIR'):
        p=folder/k; p.mkdir(exist_ok=True); os.environ[k]=str(p)
    os.environ.update(OPENCODE_DISABLE_AUTOUPDATE='1',OPENCODE_DISABLE_DEFAULT_PLUGINS='1',
        OPENCODE_DISABLE_LSP_DOWNLOAD='1',OPENCODE_DISABLE_PROJECT_CONFIG='1',
        OPENCODE_CONFIG_CONTENT=json.dumps({'model':MODEL,'permission':{'*':'deny'},'share':'disabled'}))
    return folder
def run(prompt,timeout=120):
    import shutil
    folder=settings()
    exe=os.environ.get('MOYUAN_OPENCODE') or shutil.which('opencode') or str(TMP/'opencode.exe')
    cp=subprocess.run([exe,'run','--model',MODEL,'--format','json','--',prompt],
        cwd=folder,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=timeout)
    parts=[];errors=[];sid=''
    for line in cp.stdout.splitlines():
        try:event=json.loads(line)
        except ValueError:continue
        if event.get('type')=='text':parts.append(event['part']['text'])
        if event.get('type')=='error':errors.append(str(event.get('error',{}))[:1000])
        sid=event.get('sessionID',sid)
    if cp.returncode or errors or not parts:
        raise RuntimeError(str((cp.returncode,errors,cp.stderr[-650:]))[:1450])
    return ''.join(parts),sid
if __name__=='__main__':
    try:
        out,sid=run('Reply with exactly 17.',95)
        print(json.dumps({'model':MODEL,'answer':out,'session':sid,'ok':out.strip()=='17'}),flush=True)
        sys.exit(int(out.strip()!='17'))
    except Exception as exc:
        print(type(exc).__name__,str(exc),flush=True)
        sys.exit(1)

