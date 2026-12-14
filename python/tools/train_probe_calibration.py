"""Develop neural-only calibration on retired data; the fixed cheap rankers stay frozen."""
import argparse,hashlib,json,shutil
from pathlib import Path
import numpy as np
from benchmark_experts import Experiment,read,write,export_trees,sha
from benchmark_memory import measures
from moyuan.adaptive_experts import ExpertPolicy,all_orders,query_regime
from moyuan.learned_probe import probe_features,PROBE_FEATURE_COUNT
from moyuan.tree_runtime import FastNumericalTrees as Trees
from train_expert_router import pairs

def fit(rows,gold,scorer,rounds):
    import lightgbm as lgb
    x=[];y=[];group=[]
    for r in rows:
        for budget in (8,16):
            x.append(probe_features(r,budget,pairs(r),scorer));y.extend(int(i in gold[r['id']]) for i in r['ids']);group.append(len(r['ids']))
    x=np.concatenate(x)
    model=lgb.train({'objective':'lambdarank','label_gain':[0,1],'num_leaves':15,'min_data_in_leaf':100,
        'learning_rate':.035,'lambda_l2':25,'verbosity':-1,'num_threads':4,'deterministic':True,'force_col_wise':True,'seed':20261118},
        lgb.Dataset(x,label=y,group=group),num_boost_round=rounds)
    cfg=export_trees(model);np.testing.assert_allclose(model.predict(x[:100]),Trees(cfg,feature_count=PROBE_FEATURE_COUNT).predict(x[:100]),atol=1e-10)
    return cfg

def main(root):
    e=Experiment(root);out=e.out
    if (out/'test-opened.json').exists() or (out/'frozen-policy.json').exists():raise ValueError('experiment frozen or opened')
    archive=out/'trials/01-routing-only';archive.mkdir(parents=True,exist_ok=True)
    for name in ('expert-candidate-policy.json','expert-dev-report.json','validation-predictions.json','nested-development-report.json','dev-latency.json'):
        if (out/name).exists() and not (archive/name).exists():shutil.copy2(out/name,archive/name)
    parent=read(out/'parent-policy.json');policy=ExpertPolicy(parent['experts'])
    train=read(out/'router-training-scored.json');gold=read(out/'router-training-gold.json')
    extra=[r for r in read(out/'calibration-scored.json') if query_regime(r).endswith('_structured')]
    queries={r['id']:r['query'] for split in ('dev_zh','dev_en') for r in e.items(split)}
    for r in extra:r['query']=queries[r['id']]
    gold.update(read(out/'calibration-gold.json'));fit_rows=train+extra
    dev=[r for r in read(out/'validation-scored.json') if query_regime(r).endswith('_structured')];dg=read(out/'validation-gold.json')
    assert {r['cluster'] for r in fit_rows}.isdisjoint(r['cluster'] for r in dev)
    choices=[]
    for rounds in (140,280):
        cfg=fit(fit_rows,gold,policy.scorer,rounds);model=Trees(cfg,feature_count=PROBE_FEATURE_COUNT);metrics={}
        for lang in ('zh','en'):
            ranks=[all_orders(r,policy.scorer,pairs(r),model) for r in dev if r['language']==lang]
            subset=[r for r in dev if r['language']==lang]
            metrics[lang]={m:sum(measures(rank[m],dg[r['id']])['ndcg10'] for r,rank in zip(subset,ranks))/len(subset) for m in ('student','probe8','probe16')}
        choices.append({'rounds':rounds,'config':cfg,'metrics':metrics,'macro':sum(v['probe8'] for v in metrics.values())/2})
        print({'rounds':rounds,'metrics':metrics},flush=True)
    selected=max(choices,key=lambda c:c['macro'])
    characters=sorted({r['cluster'].rsplit('-',1)[-1] for r in fit_rows},key=lambda s:hashlib.sha256(('probe242|'+s).encode()).hexdigest())
    folds={c:n%4 for n,c in enumerate(characters)};oof={}
    for fold in range(4):
        subset=[r for r in fit_rows if folds[r['cluster'].rsplit('-',1)[-1]]!=fold]
        cfg=fit(subset,gold,policy.scorer,selected['rounds']);model=Trees(cfg,feature_count=PROBE_FEATURE_COUNT)
        for r in train:
            if folds[r['cluster'].rsplit('-',1)[-1]]==fold:
                rank=all_orders(r,policy.scorer,pairs(r),model);oof[r['id']]={m:rank[m] for m in ('probe8','probe16')}
        print({'neural_calibration_fold':fold},flush=True)
    config={**parent['experts'],'structured_probe_scorer':selected['config']}
    write(out/'probe-candidate-policy.json',{'experts':config,'parameters':parent['parameters']})
    write(out/'probe-oof-rankings.json',oof)
    write(out/'probe-calibration-report.json',{'selected_rounds':selected['rounds'],'choices':[{k:v for k,v in c.items() if k!='config'} for c in choices],
        'character_folds':folds,'training_queries':len(fit_rows),'router_queries_with_oof_probe_ranks':len(oof),
        'cheap_rankers_unchanged':True,'source_parent_sha256':sha(out/'parent-policy.json')})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();main(a.root)
