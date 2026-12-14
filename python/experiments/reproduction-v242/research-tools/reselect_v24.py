"""Reconstruct the dev-optimal router from saved cross-fit evidence; no test access."""
import sys,json
from pathlib import Path
ROOT=Path('D:/moyuan-next-20261116');sys.path.insert(0,str(ROOT/'moyuan-2.4.0/tools'))
from benchmark_cascade import read,write,rankings,routed_rows,aggregate,BUDGETS,CANDIDATE_FEATURES,measures,export_trees,CascadePolicy
import lightgbm as lgb
import numpy as np
out=ROOT/'runs/v24/evaluation';seal=ROOT/'runs/v24/sealed'
assert not (out/'test-opened.json').exists()
report=read(out/'dev-report.json');chosen=max([c for c in report['selection'] if c['pairs']<=20],key=lambda c:(c['metrics']['ndcg10'],-c['pairs']))
train=read(out/'train-scored.json');dev=read(out/'dev-scored.json');tg=read(seal/'train.gold.json');dg=read(seal/'dev.gold.json')
x=np.asarray([r['route_features'] for r in train]);tr=[rankings(r,chosen['blend']) for r in train]
y=np.asarray([[measures(r['cascade'+str(b)],tg[row['id']])['ndcg10'] for b in BUDGETS] for row,r in zip(train,tr)])
y=y-y[:,0:1];trees=[]
for column in range(4):
    model=lgb.train({'objective':'regression','num_leaves':chosen['leaves'],'min_data_in_leaf':80,
        'learning_rate':.03,'lambda_l2':20,'verbosity':-1,'num_threads':4,'deterministic':True,
        'force_col_wise':True,'seed':20261116},lgb.Dataset(x,label=y[:,column]),num_boost_round=100)
    trees.append(export_trees(model))
config={'schema':1,'feature_names':list(CANDIDATE_FEATURES),'student':read(out/'student.json')['student'],
        'router':trees,'blend':chosen['blend'],'cost':chosen['cost']}
pred=routed_rows(dev,CascadePolicy(config));metrics={name:aggregate(pred,dg,name) for name in pred[0]['rankings']}
assert abs(metrics['routed']['ndcg10']-chosen['metrics']['ndcg10'])<1e-12
write(out/'candidate-policy.json',{'cascade':config,'parameters':{'rrf_k':10,'dense_weight':.5,'candidate_limit':32}})
report['selected']=chosen;report['metrics']=metrics
report['best_fixed_cascade']=max(('cascade'+str(b) for b in BUDGETS),key=lambda m:metrics[m]['ndcg10'])
write(out/'dev-report.json',report)
print(json.dumps({'selected':chosen,'metrics':metrics}),flush=True)
