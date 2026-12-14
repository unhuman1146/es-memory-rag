"""Fit neural calibration and probe routers on data disjoint from base training."""
import argparse,hashlib,json,time,math
from collections import Counter
from pathlib import Path
import numpy as np
from benchmark_experts import Experiment,read,write,sha,PROJECT,EXPERT_FEATURES,export_trees
from benchmark_memory import measures
from moyuan.tree_runtime import FastNumericalTrees as NumericalTrees
from moyuan.adaptive_experts import (probe_order,scorer_features,pre_features,post_features,all_orders,
    ExpertPolicy,EXPERT_ROUTES,CHEAP_ROUTES,SCORER_FEATURES,PRE_FEATURE_COUNT,POST_FEATURE_COUNT,query_regime,ROUTE_BUDGETS)


def role(row,split,allocations,old_cal):
    if split=='old_en':return {'REALTALK-component-0':None,'REALTALK-component-1':'calibration','REALTALK-component-2':'validation'}[row['cluster']]
    if split=='old_dev':return 'calibration' if row['group'] in old_cal else 'validation'
    return 'calibration' if row['cluster'].rsplit('-',1)[-1] in allocations['dev'][:3] else 'validation'


def collect(experiment):
    if (experiment.out/'test-opened.json').exists():raise ValueError('sealed test opened')
    config=read(experiment.out/'base-model.json');student=NumericalTrees(config['student'],feature_count=len(EXPERT_FEATURES))
    allocations=read(experiment.seal/'seal.json')['character_allocation']
    old_groups=sorted({r['group'] for r in experiment.items('old_dev')},key=lambda s:hashlib.sha256(('calibration|'+s).encode()).hexdigest())
    old_cal=set(old_groups[:5]);roles={'calibration':[],'validation':[]};gold={}
    experiment.reranker.batch_size=32
    started=time.monotonic();completed=0
    for split in ('old_dev','dev_zh','dev_en','old_en'):
        items={r['id']:r for r in experiment.items(split)};gold.update(experiment.gold(split))
        for row in experiment.features(split):
            allocation=role(row,split,allocations,old_cal)
            if allocation is None:continue
            row=dict(row);item=items[row['id']];index=experiment.index(row['group'])
            row['student']=student.predict(row['features']).tolist();row['origin']=split
            indices=list(dict.fromkeys(row['plain']+probe_order(row)))
            texts=[index.rerank_text(i,item['query']) for i in indices]
            key=hashlib.sha256(json.dumps({'query':item['query'],'texts':texts,'model':experiment.models['Qwen3-Reranker-0.6B'],
                'batch':32,'length':512,'adapter':sha(PROJECT/'src/moyuan/adapters/qwen3.py')},sort_keys=True).encode()).hexdigest()
            path=experiment.cache/('expert-pairs-'+key+'.json')
            if path.exists():scores=read(path)
            else:scores=experiment.reranker.score(item['query'],texts);write(path,scores)
            row['pair_scores']={str(i):v for i,v in zip(indices,scores)}
            roles[allocation].append(row);completed+=1
            if completed%20==0:print(json.dumps({'pairs':completed,'split':split,'seconds':round(time.monotonic()-started,1)}),flush=True)
    for allocation,rows in roles.items():
        write(experiment.out/(allocation+'-scored.json'),rows)
        write(experiment.out/(allocation+'-gold.json'),{r['id']:gold[r['id']] for r in rows})
    write(experiment.out/'calibration-split.json',{'old_calibration_groups':sorted(old_cal),'new_calibration_characters':allocations['dev'][:3],
        'new_validation_characters':allocations['dev'][3:],'counts':{k:len(v) for k,v in roles.items()},
        'base_policy_sha256':sha(experiment.out/'base-model.json'),
        'base_training_disjoint_from_calibration_and_validation':True,'neural_batch_size':32,'neural_max_length':512,
        'query_window_source_sha256':sha(PROJECT/'src/moyuan/expert_retrieval.py')})


def pairs(row):return {int(k):v for k,v in row['pair_scores'].items()}


def fit_scorer(rows,gold,rounds=100):
    import lightgbm as lgb
    matrices=[];labels=[];groups=[]
    for row in rows:
        # Each query contributes a missing-neural and a probed state, letting the
        # comparison include a fixed calibrated ranker with no neural calls.
        for budget in (0,8,16):
            matrices.append(scorer_features(row,budget,pairs(row)))
            labels.extend(int(i in gold[row['id']]) for i in row['ids']);groups.append(len(row['ids']))
    model=lgb.train({'objective':'lambdarank','label_gain':[0,1],'num_leaves':7,'min_data_in_leaf':150,
        'learning_rate':.035,'lambda_l2':20,'verbosity':-1,'num_threads':4,'deterministic':True,'force_col_wise':True,'seed':20261117},
        lgb.Dataset(np.concatenate(matrices),label=labels,group=groups,feature_name=list(SCORER_FEATURES)),num_boost_round=rounds)
    return export_trees(model)


def router_models(x,y,feature_count,leaves=7):
    import lightgbm as lgb
    models=[]
    for j in range(y.shape[1]):
        model=lgb.train({'objective':'regression','num_leaves':leaves,'min_data_in_leaf':50,
            'learning_rate':.035,'lambda_l2':25,'verbosity':-1,'num_threads':4,
            'deterministic':True,'force_col_wise':True,'seed':20261117},lgb.Dataset(x,label=y[:,j]),num_boost_round=100)
        cfg=export_trees(model)
        np.testing.assert_allclose(model.predict(x[:100]),NumericalTrees(cfg,feature_count=feature_count).predict(x[:100]),atol=1e-10)
        models.append(cfg)
    return models


def aggregate(predictions,gold,method):
    values=[measures(r['rankings'][method],gold[r['id']]) for r in predictions]
    return {k:sum(r[k] for r in values)/len(values) for k in ('ndcg10','recall10','mrr10','hit10')}


def predictions(rows,policy,rank_cache=None,pre_values=None,post_values=None):
    result=[]
    for n,row in enumerate(rows):
        scores=pairs(row);rankings=dict(rank_cache[n]) if rank_cache is not None else all_orders(row,policy.scorer,scores,policy.probe_scorer)
        if pre_values is None or policy.outside_support(row):selected,count,initial=policy.simulate(row,scores)
        else:
            values=policy.adjust_utilities(row,pre_values[n])
            initial=selected=EXPERT_ROUTES[int(np.argmax(values))];count=0
            if selected in ('probe32_raw','probe32_fused','probe24_fused'):count=len(row['plain'][:ROUTE_BUDGETS[EXPERT_ROUTES.index(selected)]])
            elif selected.startswith('probe'):
                values=policy.adjust_utilities(row,post_values[n],post=True)
                selected=EXPERT_ROUTES[int(np.argmax(values))];count=min(16 if selected.startswith('probe16') else 8,len(row['indices']))
                if selected in ('probe32_raw','probe32_fused','probe24_fused'):
                    count=len(set(row['plain'][:ROUTE_BUDGETS[EXPERT_ROUTES.index(selected)]])|set(probe_order(row)[:8]))
        rankings['routed']=rankings[selected]
        result.append({'id':row['id'],'group':row['group'],'cluster':row['cluster'],'language':row['language'],
            'origin':row['origin'],'rankings':rankings,'route':selected,'initial_route':initial,'pairs':count})
    return result


def fit(experiment):
    out=experiment.out
    if (out/'test-opened.json').exists():raise ValueError('sealed test opened')
    config=read(out/'base-model.json');train=read(out/'calibration-scored.json');dev=read(out/'validation-scored.json')
    config['max_supported_sequence_document_log']=max(float(r['features'][0][27]) for r in train if query_regime(r)=='en_sequence')+math.log(2)/10
    tg=read(out/'calibration-gold.json');dg=read(out/'validation-gold.json')
    groups=sorted({r['cluster'] for r in train},key=lambda s:hashlib.sha256(('scorer-fold|'+s).encode()).hexdigest())
    folds={g:n%4 for n,g in enumerate(groups)};utilities=np.zeros((len(train),len(EXPERT_ROUTES)))
    for fold in range(4):
        print({'fitting_scorer_fold':fold},flush=True)
        scorer=NumericalTrees(fit_scorer([r for r in train if folds[r['cluster']]!=fold],tg),feature_count=len(SCORER_FEATURES))
        for n,row in enumerate(train):
            if folds[row['cluster']]!=fold:continue
            ranks=all_orders(row,scorer,pairs(row))
            utilities[n]=[measures(ranks[m],tg[row['id']])['ndcg10'] for m in EXPERT_ROUTES]
    utilities-=utilities[:,0:1]
    scorer_config=fit_scorer(train,tg)
    scorer=NumericalTrees(scorer_config,feature_count=len(SCORER_FEATURES))
    rank_cache=[all_orders(r,scorer,pairs(r)) for r in dev]
    pre=np.asarray([pre_features(r) for r in train]);post=np.asarray([post_features(r,pairs(r)) for r in train])
    dev_pre=np.asarray([pre_features(r) for r in dev]);dev_post=np.asarray([post_features(r,pairs(r)) for r in dev])
    choices=[];utility_cache={}
    for leaves in (3,7,15):
        print({'fitting_router_leaves':leaves},flush=True)
        pre_models=router_models(pre,utilities,PRE_FEATURE_COUNT,leaves);post_models=router_models(post,utilities,POST_FEATURE_COUNT,leaves)
        pre_values=np.asarray([NumericalTrees(t,feature_count=PRE_FEATURE_COUNT).predict(dev_pre) for t in pre_models]).T
        post_values=np.asarray([NumericalTrees(t,feature_count=POST_FEATURE_COUNT).predict(dev_post) for t in post_models]).T
        utility_cache[leaves]=(pre_values,post_values)
        for cost in (0,.01,.025,.05,.1):
            for margin in (0,.01,.025):
                candidate={**config,'scorer':scorer_config,'pre_router':pre_models,'post_router':post_models,
                    'cost':cost,'margin':margin,'max_chinese_pairs':8}
                policy=ExpertPolicy(candidate);pred=predictions(dev,policy,rank_cache,pre_values,post_values)
                metrics={origin:{m:aggregate([r for r in pred if r['origin']==origin],dg,m) for m in pred[0]['rankings']}
                         for origin in sorted({r['origin'] for r in pred})}
                costs={lang:sum(r['pairs'] for r in pred if r['language']==lang)/sum(r['language']==lang for r in pred) for lang in ('zh','en')}
                score=sum(m['routed']['ndcg10'] for m in metrics.values())/len(metrics)
                # Preserve old Chinese behavior as an independent constraint.
                acceptable=metrics['old_dev']['routed']['ndcg10']>=metrics['old_dev']['legacy']['ndcg10']-.005
                english=metrics['old_en']['routed']['ndcg10']>=metrics['old_en']['fixed32']['ndcg10']-.01 and metrics['old_en']['routed']['recall10']>=metrics['old_en']['fixed32']['recall10']-.01
                chinese_rate=sum(r['pairs']>0 for r in pred if r['language']=='zh')/sum(r['language']=='zh' for r in pred)
                feasible=acceptable and english and chinese_rate<=.45 and costs['en']<=26
                choices.append({'config':candidate,'metrics':metrics,'mean_pairs':costs,'macro':score,'feasible':feasible,'leaves':leaves,
                    'routes':dict(Counter(r['route'] for r in pred))})
        # Calibrate conservative route priors on validation only, using observable
        # script and chronological metadata rather than corpus IDs or test labels.
        by_regime={key:[n for n,r in enumerate(dev) if query_regime(r)==key] for key in sorted({query_regime(r) for r in dev})}
        for cost in (0,.025,.05):
            cfg={**config,'scorer':scorer_config,'pre_router':pre_models,'post_router':post_models,'cost':cost,'margin':0.,'max_chinese_pairs':8}
            chosen_bias={}
            for regime,positions in by_regime.items():
                subset=[dev[n] for n in positions];ranks=[rank_cache[n] for n in positions];pv=pre_values[positions];qv=post_values[positions]
                options=[];p=ExpertPolicy(cfg)
                for route in range(len(EXPERT_ROUTES)):
                    for amount in (0,.01,.03,.06,.1,.2):
                        bias=[0.]*len(EXPERT_ROUTES);bias[route]=amount
                        p.bias={regime:bias};pred=predictions(subset,p,ranks,pv,qv)
                        value=aggregate(pred,dg,'routed')['ndcg10'];mean=sum(r['pairs'] for r in pred)/len(pred)
                        fraction=sum(r['pairs']>0 for r in pred)/len(pred)
                        valid=(fraction<=.45) if regime.startswith('zh') else mean<=26
                        options.append((valid,value,bias))
                chosen_bias[regime]=max(options,key=lambda x:(x[0],x[1]))[2]
            candidate={**cfg,'route_bias':chosen_bias};policy=ExpertPolicy(candidate);pred=predictions(dev,policy,rank_cache,pre_values,post_values)
            metrics={origin:{m:aggregate([r for r in pred if r['origin']==origin],dg,m) for m in pred[0]['rankings']}
                     for origin in sorted({r['origin'] for r in pred})}
            costs={lang:sum(r['pairs'] for r in pred if r['language']==lang)/sum(r['language']==lang for r in pred) for lang in ('zh','en')}
            feasible=metrics['old_dev']['routed']['ndcg10']>=metrics['old_dev']['legacy']['ndcg10']-.005 and metrics['old_en']['routed']['ndcg10']>=metrics['old_en']['fixed32']['ndcg10']-.01 and metrics['old_en']['routed']['recall10']>=metrics['old_en']['fixed32']['recall10']-.01
            choices.append({'config':candidate,'metrics':metrics,'mean_pairs':costs,'macro':sum(m['routed']['ndcg10'] for m in metrics.values())/len(metrics),
                'feasible':feasible,'leaves':leaves,'routes':dict(Counter(r['route'] for r in pred)),'validation_calibrated_route_priors':chosen_bias})
    feasible=[c for c in choices if c['feasible']]
    selected=max(feasible or choices,key=lambda c:c['macro'])
    # Independent complexity/cost selection for observable memory representations.
    # One global complexity needlessly traded conversational English recall for
    # structured Chinese quality. Training remains disjoint; only validation
    # selects these profiles, and held-out character labels remain unavailable.
    positions={key:[n for n,r in enumerate(dev) if query_regime(r)==key] for key in sorted({query_regime(r) for r in dev})}
    options={key:[] for key in positions}
    for c in choices:
        p=ExpertPolicy(c['config']);pv,qv=utility_cache[c['leaves']]
        pred=predictions(dev,p,rank_cache,pv,qv)
        for key,indices in positions.items():
            rows=[pred[n] for n in indices];metric=aggregate(rows,dg,'routed');old=aggregate(rows,dg,'legacy');neural=aggregate(rows,dg,'fixed32')
            fraction=sum(r['pairs']>0 for r in rows)/len(rows);mean=sum(r['pairs'] for r in rows)/len(rows)
            valid=fraction<=.45 if key.startswith('zh') else mean<=26
            if key=='zh_sequence':valid=valid and metric['ndcg10']>=old['ndcg10']-.005 and metric['recall10']>=old['recall10']-.01
            if key.startswith('en'):valid=valid and metric['ndcg10']>=neural['ndcg10']-.01 and metric['recall10']>=neural['recall10']-.01
            options[key].append((valid,metric['ndcg10'],c))
    regime_routers={};regime_selection={};valid_all=True
    for key,values in options.items():
        valid,value,c=max(values,key=lambda x:(x[0],x[1]));valid_all=valid_all and valid
        cfg=c['config'];regime_routers[key]={k:cfg[k] for k in ('pre_router','post_router','cost','margin')}
        regime_routers[key]['bias']=cfg.get('route_bias',{}).get(key,[0.]*len(EXPERT_ROUTES))
        regime_selection[key]={'valid':valid,'ndcg10':value,'leaves':c['leaves'],'cost':cfg['cost'],'margin':cfg['margin']}
    combined={**selected['config'],'regime_routers':regime_routers};p=ExpertPolicy(combined)
    pred=predictions(dev,p,rank_cache)
    metrics={origin:{m:aggregate([r for r in pred if r['origin']==origin],dg,m) for m in pred[0]['rankings']}
             for origin in sorted({r['origin'] for r in pred})}
    costs={lang:sum(r['pairs'] for r in pred if r['language']==lang)/sum(r['language']==lang for r in pred) for lang in ('zh','en')}
    selected={'config':combined,'metrics':metrics,'mean_pairs':costs,'macro':sum(m['routed']['ndcg10'] for m in metrics.values())/len(metrics),
        'feasible':valid_all,'leaves':'validation-selected per observable regime','routes':dict(Counter(r['route'] for r in pred)),
        'regime_selection':regime_selection}
    write(out/'expert-candidate-policy.json',{'experts':selected['config'],'parameters':{'rrf_k':10,'dense_weight':.5,'candidate_limit':32}})
    pred=predictions(dev,ExpertPolicy(selected['config']),rank_cache);write(out/'validation-predictions.json',pred)
    best_fixed=max(CHEAP_ROUTES,key=lambda m:sum(v[m]['ndcg10'] for v in selected['metrics'].values())/len(selected['metrics']))
    report={'selected':{k:v for k,v in selected.items() if k!='config'},'best_fixed_cheap_selected_on_validation':best_fixed,
        'crossfit_calibration_clusters':folds,'calibration_queries':len(train),'validation_queries':len(dev),
        'selection':[{**{k:v for k,v in c.items() if k not in ('config','metrics')},'cost':c['config']['cost'],'margin':c['config']['margin']} for c in choices],
        'oracle_headroom':sum(max(measures(r['rankings'][m],dg[r['id']])['ndcg10'] for m in EXPERT_ROUTES) for r in pred)/len(pred)}
    write(out/'expert-dev-report.json',report);print(json.dumps({k:v for k,v in report.items() if k!='selection'}),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--stage',choices=['collect','fit'],required=True);args=p.parse_args()
    e=Experiment(args.root);{'collect':collect,'fit':fit}[args.stage](e)

if __name__=='__main__':main()
