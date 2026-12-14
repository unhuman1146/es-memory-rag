"""Reselect from existing development trials after tightening the Chinese call-rate cap."""
import argparse,shutil
from pathlib import Path
from benchmark_experts import Experiment,read,write,sha
from train_expert_router import predictions,aggregate
from moyuan.adaptive_experts import ExpertPolicy

def main(root):
    e=Experiment(root);out=e.out
    if (out/'frozen-policy.json').exists() or (out/'test-opened.json').exists():raise ValueError('experiment frozen or opened')
    archive=out/'trials/02-neural-calibration';archive.mkdir(parents=True)
    for name in ('expert-candidate-policy.json','expert-dev-report.json','validation-predictions.json','dev-latency.json'):
        shutil.copy2(out/name,archive/name)
    cfg=read(out/'expert-candidate-policy.json');report=read(out/'expert-dev-report.json');old=report['selected']['regime_selection']['zh_structured']
    choices=[]
    for trial in report['selection']:
        v=trial['zh_structured'];v['valid']=v['valid'] and v['neural_fraction']<=.40;choices.append(v)
    best=max(choices,key=lambda v:(v['valid'],v['objective'],-v['mean_pairs']))
    assert best['leaves']==old['leaves'],'requires refitting saved alternative complexity'
    profile=cfg['experts']['structured_routers_v2']['zh_structured'];profile.update(cost=best['cost'],margin=best['margin'])
    rows=read(out/'validation-scored.json');gold=read(out/'validation-gold.json');pred=predictions(rows,ExpertPolicy(cfg['experts']))
    report['selected']['metrics']={origin:{m:aggregate([r for r in pred if r['origin']==origin],gold,m) for m in pred[0]['rankings']} for origin in sorted({r['origin'] for r in pred})}
    report['selected']['regime_selection']['zh_structured']=best
    report['latency_headroom_selection']={'reason':'measured dev Chinese median 75.5 ms was too close to the 80 ms limit',
        'development_neural_fraction_cap':.40,'previous_policy_sha256':sha(archive/'expert-candidate-policy.json'),
        'same_rankers_and_router_trees':True,'new_test_still_closed':True}
    write(out/'expert-candidate-policy.json',cfg);write(out/'expert-dev-report.json',report);write(out/'validation-predictions.json',pred)
    print(best,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();main(a.root)
