from pathlib import Path
import shutil,json,hashlib
from datetime import datetime,timezone
root=Path('D:/moyuan-next-20261116');old=root/'moyuan-2.4.1';new=root/'moyuan-2.4.2'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
assert not new.exists()
shutil.copytree(old,new,ignore=shutil.ignore_patterns('__pycache__','build','dist','*.egg-info','.test-temp','test-results.json','test-run.log'))
for rel in ['pyproject.toml','src/moyuan/version.py','src/moyuan/__init__.py','tests/test_version.py','README.md','examples/moyuan.experts-evaluation.json']:
    p=new/rel
    if p.exists():p.write_text(p.read_text(encoding='utf-8').replace('2.4.1','2.4.2'),encoding='utf-8')
prior=root/'runs/v241';run=root/'runs/v242';seal=run/'sealed';seal.mkdir(parents=True)
previous=read(prior/'sealed/seal.json')
mapping={'corpora.json':'corpora.json'}
for lang in ('zh','en'):
    for suffix in ('gold','queries'):
        for split in ('train','dev'):mapping[f'{split}_{lang}.{suffix}.json']=f'{split}_{lang}.{suffix}.json'
        mapping[f'reserve_{lang}.{suffix}.json']=f'test_{lang}.{suffix}.json'
        mapping[f'test_{lang}.{suffix}.json']=f'router_train_{lang}.{suffix}.json'
for source,target in mapping.items():shutil.copy2(prior/'sealed'/source,seal/target)
protocol={**previous,'created_utc':datetime.now(timezone.utc).isoformat(),
    'previous_seal_sha256':sha(prior/'sealed/seal.json'),
    'character_allocation':{k:v for k,v in previous['character_allocation'].items() if k not in ('test','reserve')},
    'counts':{k:v for k,v in previous['counts'].items() if not k.startswith(('test','reserve'))},
    'rules':['freeze source, policy, models and all predictions before opening new test labels',
             'previous v241 main test is explicitly retired and used only for router training',
             'new test is the previously unopened eight reserve characters, both translations kept together',
             'old external 48 questions are regression only, not a new blind test',
             'no change to predeclared quality and latency thresholds; remain on 2.4.x'],
    'files':{target:sha(seal/target) for target in mapping.values()}}
protocol['character_allocation'].update(router_train=previous['character_allocation']['test'],test=previous['character_allocation']['reserve'])
for lang in ('zh','en'):
    protocol['counts'].update({f'test_{lang}':768,f'router_train_{lang}':768})
write(seal/'seal.json',protocol)
shutil.copytree(prior/'sealed_external',run/'sealed_external')
out=run/'evaluation';(out/'cache').mkdir(parents=True)
for name in ['base-model.json','base-dev-report.json','calibration-scored.json','calibration-gold.json','validation-scored.json','validation-gold.json','calibration-split.json']:
    shutil.copy2(prior/'evaluation'/name,out/name)
shutil.copy2(prior/'evaluation/frozen-policy.json',out/'parent-policy.json')
for p in (new/'tools').glob('*.py'):
    text=p.read_text(encoding='utf-8')
    if 'v241' in text or '2.4.1' in text:p.write_text(text.replace('v241','v242').replace('2.4.1','2.4.2'),encoding='utf-8')
p=new/'tools/benchmark_experts.py';t=p.read_text(encoding='utf-8')
t=t.replace("if split in ('train_zh','train_en','dev_zh','dev_en','test_zh','test_en'):","if split in ('train_zh','train_en','dev_zh','dev_en','test_zh','test_en','router_train_zh','router_train_en'):")
t=t.replace("self.cache/f'group-{group}-{key}.npy'","self.root/'runs/v241/evaluation/cache'/f'group-{group}-{key}.npy',self.cache/f'group-{group}-{key}.npy'")
p.write_text(t,encoding='utf-8')
write(run/'experiment-start.json',{'created_utc':datetime.now(timezone.utc).isoformat(),'version':'2.4.2',
    'parent_policy_sha256':sha(out/'parent-policy.json'),'seal_sha256':sha(seal/'seal.json'),
    'plan':'Keep every fixed ranker and sequential-memory route unchanged. Learn structured-memory routing with query intent, ranker disagreement and neural winner evidence. Train router on retired eight characters; validate on existing development characters; final new test uses unopened reserve characters.'})
print(new)
