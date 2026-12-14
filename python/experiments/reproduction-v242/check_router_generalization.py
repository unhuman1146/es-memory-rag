"""Nested character-disjoint development check; never accesses new test files."""
from pathlib import Path
import sys,copy,json
import numpy as np
root=Path('D:/moyuan-next-20261116');project=root/'moyuan-2.4.2'
sys.path.insert(0,str(project/'tools'));sys.path.insert(0,str(project/'src'))
from train_structured_router import fit_models,values,choose_post
from benchmark_experts import read,write
from benchmark_memory import measures
from train_expert_router import pairs,predictions,aggregate
from moyuan.adaptive_experts import ExpertPolicy,EXPERT_ROUTES,all_orders
from moyuan.route_features import pre_features_v2,post_features_v2
from evaluate_experts import comparison
out=root/'runs/v242/evaluation';cfg=read(out/'expert-candidate-policy.json')['experts'];policy=ExpertPolicy(cfg)
rows=read(out/'router-training-scored.json');gold=read(out/'router-training-gold.json');report=read(out/'expert-dev-report.json')
rank=[all_orders(r,policy.scorer,pairs(r)) for r in rows]
y=np.asarray([[measures(ranks[m],gold[r['id']])['ndcg10']+.1*measures(ranks[m],gold[r['id']])['recall10'] for m in EXPERT_ROUTES] for r,ranks in zip(rows,rank)])
y-=y[:,0:1]
pre=np.asarray([pre_features_v2(r,policy.scorer) for r in rows]);post=np.asarray([post_features_v2(r,policy.scorer,pairs(r)) for r in rows])
characters=report['router_training_characters'];folds=report['post_policy_crossfit_character_folds']
names=[r['cluster'].rsplit('-',1)[-1] for r in rows];rf=np.array([folds[c] for c in names]);result=[]
for fold in range(4):
    outer=np.flatnonzero(rf!=fold);held=np.flatnonzero(rf==fold)
    chars=[c for c in characters if folds[c]!=fold];inner={c:n%3 for n,c in enumerate(chars)}
    for leaves,lang in ((7,'zh'),(15,'en')):
        targets=y[outer].copy();oof=np.zeros_like(targets)
        for sub in range(3):
            positions=[j for j,i in enumerate(outer) if inner[names[i]]==sub];train=[i for i in outer if inner[names[i]]!=sub]
            models=fit_models(post[train],y[train],leaves);oof[positions]=values(models,post[outer[positions]])
        for j,i in enumerate(outer):targets[j,4:8]=y[i,choose_post(oof[j],rows[i])]
        before=fit_models(pre[outer],targets,leaves);after=fit_models(post[outer],y[outer],leaves)
        local=copy.deepcopy(cfg);regime=lang+'_structured'
        local['structured_routers_v2'][regime].update(pre_router=before,post_router=after)
        positions=[i for i in held if rows[i]['language']==lang]
        pv=values(before,pre[positions]);qv=values(after,post[positions])
        result.extend(predictions([rows[i] for i in positions],ExpertPolicy(local),[rank[i] for i in positions],pv,qv))
        print({'outer_fold':fold,'language':lang,'heldout_queries':len(positions)},flush=True)
result.sort(key=lambda r:r['id']);write(out/'nested-development-predictions.json',result)
summary={}
for lang in ('zh','en'):
    subset=[r for r in result if r['language']==lang]
    summary[lang]={'metrics':{m:aggregate(subset,gold,m) for m in subset[0]['rankings']},
        'vs_student':comparison(subset,gold,'student'),'vs_calibrated':comparison(subset,gold,'calibrated'),
        'neural_fraction':sum(r['pairs']>0 for r in subset)/len(subset),'mean_pairs':sum(r['pairs'] for r in subset)/len(subset)}
write(out/'nested-development-report.json',{'role':'development only, not fresh blind test','nesting':'4 outer character folds, 3 inner post-policy folds; translations grouped',
    'results':summary});print(json.dumps(summary),flush=True)
