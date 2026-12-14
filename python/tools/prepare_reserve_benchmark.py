"""Promote untouched v241 reserve characters to a new, explicitly versioned holdout."""
import argparse,hashlib,json,shutil
from datetime import datetime,timezone
from pathlib import Path

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main(root):
    prior=root/'runs/v241';run=root/'runs/v242';seal=run/'sealed'
    if seal.exists():raise ValueError('new seal already exists; never overwrite')
    old=read(prior/'sealed/seal.json')
    for name,digest in old['files'].items():
        if sha(prior/'sealed'/name)!=digest:raise ValueError('historical sealed bytes changed')
    mapping={'corpora.json':'corpora.json'}
    for lang in ('zh','en'):
        for suffix in ('gold','queries'):
            for split in ('train','dev'):mapping[f'{split}_{lang}.{suffix}.json']=f'{split}_{lang}.{suffix}.json'
            mapping[f'reserve_{lang}.{suffix}.json']=f'test_{lang}.{suffix}.json'
            mapping[f'test_{lang}.{suffix}.json']=f'router_train_{lang}.{suffix}.json'
    seal.mkdir(parents=True)
    for before,after in mapping.items():shutil.copy2(prior/'sealed'/before,seal/after)
    allocation={k:v for k,v in old['character_allocation'].items() if k not in ('test','reserve')}
    allocation.update(router_train=old['character_allocation']['test'],test=old['character_allocation']['reserve'])
    counts={k:v for k,v in old['counts'].items() if not k.startswith(('test','reserve'))}
    for lang in ('zh','en'):counts.update({f'test_{lang}':old['counts'][f'reserve_{lang}'],f'router_train_{lang}':old['counts'][f'test_{lang}']})
    protocol={**old,'created_utc':datetime.now(timezone.utc).isoformat(),'previous_seal_sha256':sha(prior/'sealed/seal.json'),
        'character_allocation':allocation,'counts':counts,
        'rules':['freeze source, models, policy and all predictions before opening new test gold',
                 'v241 test retired to router training; reserve characters form the new test',
                 'old external data are regression only; original quality and latency gates unchanged'],
        'files':{after:sha(seal/after) for after in mapping.values()}}
    (seal/'seal.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    if not (run/'sealed_external').exists():shutil.copytree(prior/'sealed_external',run/'sealed_external')
    print({'counts':counts,'new_test_characters':allocation['test'],'test_gold_parsed':False},flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);a=p.parse_args();main(a.root)
