from pathlib import Path
import shutil,json,hashlib,urllib.request
ROOT=Path('D:/moyuan-next-20261116')
SOURCE=ROOT/'moyuan-2.4.3'
RUN=ROOT/'runs/v243'
def write(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
assert not SOURCE.exists(),'Never overwrite an existing iteration'
shutil.copytree(ROOT/'moyuan-2.4.2',SOURCE,ignore=shutil.ignore_patterns('__pycache__','*.pyc','build','*.egg-info','.test-temp','.pytest_cache','dist','SHA256SUMS.json'))
(SOURCE/'benchmarks/experts').rename(SOURCE/'benchmarks/experts-v242')
shutil.copy2(SOURCE/'docs/EXPERT_RESULTS.md',SOURCE/'docs/EXPERT_RESULTS_2.4.2.md')
for rel in ('pyproject.toml','src/moyuan/version.py'):
    p=SOURCE/rel;p.write_text(p.read_text(encoding='utf-8').replace('2.4.2','2.4.3'),encoding='utf-8')
RUN.mkdir(parents=True)
write(RUN/'parent.json',{'version':'2.4.2','policy_sha256':hashlib.sha256((ROOT/'runs/v242/evaluation/frozen-policy.json').read_bytes()).hexdigest(),
    'retired_sets':['v241 test','v242 test','external LongMemEval subset'],'fresh_source':'TBD; no new labels opened'})
req=urllib.request.Request('https://huggingface.co/api/datasets/C1754955896/Lifebenchv2.0/tree/main?recursive=true&limit=1000',headers={'User-Agent':'Moyuan-Evaluation/2.4.3'})
with urllib.request.urlopen(req,timeout=60) as r:listing=json.load(r)
write(RUN/'lifebench-files.json',listing)
with urllib.request.urlopen('https://huggingface.co/api/datasets/C1754955896/Lifebenchv2.0',timeout=60) as r:metadata=json.load(r)
write(RUN/'lifebench-metadata.json',{k:metadata.get(k) for k in ('id','sha','lastModified','cardData','siblings')})
print(json.dumps({'source':str(SOURCE),'revision':metadata['sha'],'files':[(x['path'],x.get('size')) for x in listing if x['type']=='file' and ('locomo' in x['path'] or x['path'].count('/')<1)]}))
