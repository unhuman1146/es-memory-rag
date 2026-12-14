from pathlib import Path
import urllib.request,json,hashlib,sys,time
sys.stdout.reconfigure(encoding='utf-8')
root=Path('D:/moyuan-next-20261116');run=root/'runs/v243';dest=root/'data/lifebench-v2'
dest.mkdir(parents=True,exist_ok=True)
meta=json.loads((run/'lifebench-metadata.json').read_text(encoding='utf-8'));rev=meta['sha'];out={}
for name in ('README.md','locomo_format/lifebench_locomo_conversation_format_v2.0_3380QA.json','locomo_format/lifebench_locomo_conversation_format_v2.0_3380QA_en.json'):
    p=dest/Path(name).name
    if not p.exists():
        req=urllib.request.Request(f'https://huggingface.co/datasets/C1754955896/Lifebenchv2.0/resolve/{rev}/{name}',headers={'User-Agent':'Moyuan-Evaluation/2.4.3'})
        with urllib.request.urlopen(req,timeout=90) as r,p.with_suffix(p.suffix+'.part').open('wb') as f:
            while chunk:=r.read(1024*1024):f.write(chunk)
        p.with_suffix(p.suffix+'.part').rename(p)
    out[p.name]={'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size}
(dest/'manifest.json').write_text(json.dumps({'revision':rev,'source':'C1754955896/Lifebenchv2.0','files':out},indent=2)+'\n',encoding='utf-8')
for lang,suffix in [('zh',''),('en','_en')]:
    data=json.loads((dest/f'lifebench_locomo_conversation_format_v2.0_3380QA{suffix}.json').read_text(encoding='utf-8'))
    print(lang,'root',type(data).__name__,'len',len(data),'keys',list(data)[:10] if isinstance(data,dict) else list(data[0]))
    if isinstance(data,list):
        print('identities',[{k:v for k,v in r.items() if k in ('sample_id','user_id','id')} for r in data])
        # Only a schema, never test questions or labels.
        for k,v in data[0].items():print(k,type(v).__name__,len(v) if isinstance(v,(list,dict)) else '')
print(json.dumps(out))
