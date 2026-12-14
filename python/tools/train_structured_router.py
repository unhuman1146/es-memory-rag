"""Train only on retired characters; keep rankers and conversation routes fixed."""
import argparse,copy,hashlib,json
from pathlib import Path
import numpy as np
from benchmark_experts import Experiment,read,write,export_trees
from benchmark_memory import measures
from train_expert_router import aggregate,predictions,pairs
from moyuan.adaptive_experts import ExpertPolicy,EXPERT_ROUTES,CHEAP_ROUTES,ROUTE_BUDGETS,all_orders,query_regime
from moyuan.route_features import pre_features_v2,post_features_v2,PRE_V2_COUNT,POST_V2_COUNT
from moyuan.tree_runtime import FastNumericalTrees as Trees

def fit_models(x,y,leaves):
    import lightgbm as lgb
    result=[]
    for col in range(y.shape[1]):
        model=lgb.train({'objective':'regression','num_leaves':leaves,'min_data_in_leaf':40,
            'learning_rate':.035,'lambda_l2':20,'verbosity':-1,'num_threads':4,
            'deterministic':True,'force_col_wise':True,'seed':20261118},
            lgb.Dataset(x,label=y[:,col]),num_boost_round=140)
        cfg=export_trees(model)
        np.testing.assert_allclose(model.predict(x[:60]),Trees(cfg,feature_count=x.shape[1]).predict(x[:60]),atol=1e-10)
        result.append(cfg)
    return result

def values(models,x):return np.asarray([Trees(t,feature_count=x.shape[1]).predict(x) for t in models]).T

def choose_post(v,row,cost=0):
    score=np.asarray(v).copy()-np.maximum(np.asarray(ROUTE_BUDGETS)-8,0)/16*cost
    if row['language']=='zh':score[np.asarray(ROUTE_BUDGETS)>8]=-np.inf
    return int(np.argmax(score))

def main(root):
    e=Experiment(root);out=e.out
    if (out/'test-opened.json').exists() or (out/'frozen-policy.json').exists():raise ValueError('new experiment frozen or opened')
    parent=read(out/('probe-candidate-policy.json' if (out/'probe-candidate-policy.json').exists() else 'parent-policy.json'));config=parent['experts'];policy=ExpertPolicy(config)
    train=read(out/'router-training-scored.json');tg=read(out/'router-training-gold.json')
    dev=read(out/'validation-scored.json');dg=read(out/'validation-gold.json')
    assert all(query_regime(r).endswith('_structured') for r in train)
    assert {r['cluster'] for r in train}.isdisjoint(r['cluster'] for r in dev)
    ranks=[all_orders(r,policy.scorer,pairs(r)) for r in train]
    if policy.probe_scorer is not None:
        oof=read(out/'probe-oof-rankings.json')
        for r,rank in zip(train,ranks):rank.update(oof[r['id']])
    utility=np.asarray([[measures(rank[m],tg[r['id']])['ndcg10']+.1*measures(rank[m],tg[r['id']])['recall10']
        for m in EXPERT_ROUTES] for r,rank in zip(train,ranks)])
    utility-=utility[:,0:1]
    xpre=np.asarray([pre_features_v2(r,policy.scorer) for r in train])
    xpost=np.asarray([post_features_v2(r,policy.scorer,pairs(r)) for r in train])
    rank_cache=[all_orders(r,policy.scorer,pairs(r),policy.probe_scorer) for r in dev]
    structured=[i for i,r in enumerate(dev) if query_regime(r).endswith('_structured')]
    devpre=np.asarray([pre_features_v2(r,policy.scorer) for r in dev]);devpost=np.asarray([post_features_v2(r,policy.scorer,pairs(r)) for r in dev])
    characters=sorted({r['cluster'].rsplit('-',1)[-1] for r in train},key=lambda s:hashlib.sha256(('router242|'+s).encode()).hexdigest())
    folds={c:n%4 for n,c in enumerate(characters)};rowfold=np.array([folds[r['cluster'].rsplit('-',1)[-1]] for r in train])
    options={'zh_structured':[],'en_structured':[]};trials=[]
    for leaves in (7,15):
        oof=np.zeros_like(utility)
        for fold in range(4):
            print({'leaves':leaves,'post_crossfit_fold':fold},flush=True)
            models=fit_models(xpost[rowfold!=fold],utility[rowfold!=fold],leaves)
            oof[rowfold==fold]=values(models,xpost[rowfold==fold])
        # A pre-probe action learns realized held-out post-probe decisions,
        # not an oracle maximum over actions. Both translations share folds.
        targets=utility.copy()
        for n,r in enumerate(train):
            choice=choose_post(oof[n],r)
            targets[n,4:8]=utility[n,choice]
        pre=fit_models(xpre,targets,leaves);post=fit_models(xpost,utility,leaves)
        pv=values(pre,devpre);qv=values(post,devpost)
        for cost in (0,.005,.01,.02,.04):
            for margin in (0,.005,.015):
                cfg=copy.deepcopy(config)
                setting={'pre_router':pre,'post_router':post,'cost':cost,'margin':margin,'bias':[0.]*len(EXPERT_ROUTES)}
                cfg['structured_routers_v2']={k:setting for k in options}
                p=ExpertPolicy(cfg)
                rows=predictions([dev[i] for i in structured],p,[rank_cache[i] for i in structured],pv[structured],qv[structured])
                detail={}
                for regime in options:
                    subset=[r for r in rows if r['language']==regime[:2]]
                    metric=aggregate(subset,dg,'routed');student=aggregate(subset,dg,'student');fixed=aggregate(subset,dg,'fixed32')
                    cheap={m:aggregate(subset,dg,m) for m in CHEAP_ROUTES}
                    fraction=sum(r['pairs']>0 for r in subset)/len(subset);mean=sum(r['pairs'] for r in subset)/len(subset)
                    deltas=[]
                    for group in sorted({r['cluster'] for r in subset}):
                        g=[r for r in subset if r['cluster']==group]
                        deltas.append(aggregate(g,dg,'routed')['ndcg10']-aggregate(g,dg,'student')['ndcg10'])
                    valid=(fraction<=.40 if regime.startswith('zh') else mean<=26)
                    valid=valid and metric['recall10']>=max(m['recall10'] for m in cheap.values())-.01
                    if regime.startswith('en'):valid=valid and metric['ndcg10']>=fixed['ndcg10']-.01 and metric['recall10']>=fixed['recall10']-.01
                    gain=metric['ndcg10']-max(m['ndcg10'] for m in cheap.values())
                    objective=gain-.3*float(np.std(deltas))
                    data={'leaves':leaves,'cost':cost,'margin':margin,'metric':metric,'gain':gain,'cluster_gains':deltas,
                          'valid':bool(valid),'neural_fraction':fraction,'mean_pairs':mean,'objective':objective}
                    detail[regime]=data;options[regime].append((data,setting))
                trials.append(detail)
        print({'finished_leaves':leaves},flush=True)
    chosen={};selection={}
    for regime,choices in options.items():
        info,setting=max(choices,key=lambda v:(v[0]['valid'],v[0]['objective'],-v[0]['mean_pairs']))
        chosen[regime]=setting;selection[regime]=info
    final={**config,'structured_routers_v2':chosen};policy=ExpertPolicy(final)
    pred=predictions(dev,policy,rank_cache);metrics={origin:{m:aggregate([r for r in pred if r['origin']==origin],dg,m) for m in pred[0]['rankings']} for origin in sorted({r['origin'] for r in pred})}
    old=predictions(dev,ExpertPolicy(config),rank_cache)
    assert all(a['rankings']['routed']==b['rankings']['routed'] and a['route']==b['route'] and a['pairs']==b['pairs']
               for r,a,b in zip(dev,pred,old) if query_regime(r).endswith('_sequence'))
    report={'selected':{'feasible':all(v['valid'] for v in selection.values()),'metrics':metrics,'regime_selection':selection},
            'router_training_queries':len(train),'router_training_characters':characters,'post_policy_crossfit_character_folds':folds,
            'scorer_and_student_unchanged':True,'sequence_routes_unchanged':True,'selection':trials,
            'neural_only_calibration':policy.probe_scorer is not None,
            'selection_rule':'quality minus 0.3 times character gain standard deviation, under original latency/recall floors',
            'training_role':'previous test retired before training; unopened reserve is new test'}
    write(out/'expert-candidate-policy.json',{'experts':final,'parameters':parent['parameters']})
    write(out/'expert-dev-report.json',report);write(out/'validation-predictions.json',pred)
    print(json.dumps({k:v for k,v in report.items() if k!='selection'}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();main(a.root)
