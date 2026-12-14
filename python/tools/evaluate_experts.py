"""Freeze before prediction; open all holdout labels only after prediction hashes exist."""
import argparse,hashlib,json,time
from collections import Counter,defaultdict
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from benchmark_experts import Experiment,read,write,sha,PROJECT
from benchmark_memory import measures
from train_expert_router import aggregate
from moyuan.adaptive_experts import ExpertPolicy,CHEAP_ROUTES,EXPERT_ROUTES,probe_order,all_orders

SPLITS=('test_zh','test_en','external_en','regression_zh','old_en')

def check(e,config):
    for name,digest in config['source_files'].items():
        if sha(PROJECT/name)!=digest:raise ValueError('frozen source changed: '+name)
    for folder,digest in config['seals'].items():
        if sha(e.root/folder/'seal.json')!=digest:raise ValueError('seal changed')
    for name,manifest in config['models'].items():
        if e.models[name]!=manifest:raise ValueError('model manifest changed')
        for filename,entry in manifest['files'].items():
            if sha(e.root/'models'/name/filename)!=entry['sha256']:raise ValueError('model asset changed: '+filename)

def freeze(e):
    path=e.out/'frozen-policy.json'
    if path.exists() or (e.out/'test-opened.json').exists():raise ValueError('experiment already frozen/opened')
    report=read(e.out/'expert-dev-report.json')
    if not report['selected']['feasible']:raise ValueError('development constraints failed')
    policy=read(e.out/'expert-candidate-policy.json')
    latency=read(e.out/'dev-latency.json')
    if not latency['latency_gate_passed'] or latency['policy_sha256']!=sha(e.out/'expert-candidate-policy.json'):
        raise ValueError('matching development latency evidence required')
    parent=read(e.out/'parent-policy.json')
    for key in ('legacy','student','scorer','pre_router','post_router','regime_routers'):
        if policy['experts'][key]!=parent['experts'][key]:raise ValueError('frozen cheap rankers or sequence routers changed')
    predictions=read(e.out/'validation-predictions.json');gold=read(e.out/'validation-gold.json')
    best={lang:max(CHEAP_ROUTES,key=lambda m:aggregate([r for r in predictions if r['language']==lang],gold,m)['ndcg10']) for lang in ('zh','en')}
    files=list((PROJECT/'src/moyuan').rglob('*.py'))+list((PROJECT/'tools').glob('*.py'))
    config={**policy,'created_utc':datetime.now(timezone.utc).isoformat(),'version_line':'2.4.x',
        'best_fixed_cheap_by_language':best,'source_files':{p.relative_to(PROJECT).as_posix():sha(p) for p in files},
        'seals':{f'runs/v242/{n}':sha(e.root/f'runs/v242/{n}/seal.json') for n in ('sealed','sealed_external')},
        'models':e.models,'development_report_sha256':sha(e.out/'expert-dev-report.json'),
        'development_latency_sha256':sha(e.out/'dev-latency.json'),'parent_policy_sha256':sha(e.out/'parent-policy.json'),
        'neural_batch_size':32,'neural_max_length':512,'splits':SPLITS,
        'execution_protocol':'single-query encoding; every fixed route and adaptive route calls the same production rank method with its exact ordered neural batches',
        'external_en_role':'retired regression, not fresh holdout'}
    check(e,config)
    write(path,config);print({'frozen_policy_sha256':sha(path),'fixed_comparators':best},flush=True)

def neural_scores(e,row,item):
    index=e.index(row['group']);indices=list(dict.fromkeys(row['plain']+probe_order(row)))
    texts=[index.rerank_text(i,item['query']) for i in indices]
    key=hashlib.sha256(json.dumps({'query':item['query'],'texts':texts,'model':e.models['Qwen3-Reranker-0.6B'],
        'batch':32,'length':512,'adapter':sha(PROJECT/'src/moyuan/adapters/qwen3.py')},sort_keys=True).encode()).hexdigest()
    path=e.cache/('expert-pairs-'+key+'.json')
    if path.exists():scores=read(path)
    else:scores=e.reranker.score(item['query'],texts);write(path,scores)
    if len(scores)!=len(indices) or not np.isfinite(scores).all():raise ValueError('invalid neural scores')
    return dict(zip(indices,scores))

def predict(e):
    config=read(e.out/'frozen-policy.json');check(e,config)
    if (e.out/'test-opened.json').exists():raise ValueError('labels already opened; predictions immutable')
    policy=ExpertPolicy(config['experts']);e.reranker.batch_size=32;started=time.monotonic()
    for split in SPLITS:
        path=e.out/(split+'-predictions.json')
        if path.exists():continue
        items={r['id']:r for r in e.items(split)};partial=e.out/(split+'-partial.json');result=[]
        if partial.exists():
            saved=read(partial)
            if saved['policy_sha256']!=sha(e.out/'frozen-policy.json'):raise ValueError('partial prediction from a different policy')
            result=saved['rows']
        done={r['id'] for r in result}
        for n,row in enumerate(e.features(split,online=True),1):
            if row['id'] in done:continue
            row={**row,'query':items[row['id']]['query'],'student':policy.student.predict(row['features']).tolist()}
            index=e.index(row['group']);mapping=dict(zip(row['indices'],row['ids']));local={}
            def score_exact(indices):
                key_tuple=tuple(indices)
                if key_tuple in local:return local[key_tuple]
                texts=[index.rerank_text(i,row['query']) for i in indices]
                key=hashlib.sha256(json.dumps({'query':row['query'],'texts':texts,'model':e.models['Qwen3-Reranker-0.6B'],
                    'batch':32,'length':512,'adapter':sha(PROJECT/'src/moyuan/adapters/qwen3.py')},sort_keys=True).encode()).hexdigest()
                cache=e.cache/('expert-exact-pairs-'+key+'.json')
                values=read(cache) if cache.exists() else e.reranker.score(row['query'],texts)
                if not cache.exists():write(cache,values)
                local[key_tuple]=values;return values
            rankings={}
            for method in EXPERT_ROUTES+('fixed32',):
                indices,_=policy.rank(row,score_exact,route=method);rankings[method]=[mapping[i] for i in indices[:10]]
            indices,trace=policy.rank(row,score_exact);rankings['routed']=[mapping[i] for i in indices[:10]]
            route=trace['selected'];count=trace['reranker_pairs'];initial=trace['initial_route']
            result.append({'id':row['id'],'group':row['group'],'cluster':row['cluster'],'language':row['language'],
                'origin':split,'rankings':rankings,'selected_result':rankings['routed'],'exact_online_execution':True,
                'route':route,'initial_route':initial,'pairs':count})
            if n%32==0:
                write(partial,{'policy_sha256':sha(e.out/'frozen-policy.json'),'rows':result})
                print({'split':split,'predicted':n,'total':len(items),'seconds':round(time.monotonic()-started)},flush=True)
        write(path,result)
    check(e,config)
    write(e.out/'predictions-complete.json',{'created_utc':datetime.now(timezone.utc).isoformat(),
        'frozen_policy_sha256':sha(e.out/'frozen-policy.json'),
        'predictions_sha256':{s:sha(e.out/(s+'-predictions.json')) for s in SPLITS}})

def comparison(rows,gold,baseline):
    groups=defaultdict(list);recalls=[]
    for r in rows:
        a=measures(r['rankings']['routed'],gold[r['id']]);b=measures(r['rankings'][baseline],gold[r['id']])
        groups[r['cluster']].append(a['ndcg10']-b['ndcg10']);recalls.append(a['recall10']-b['recall10'])
    values=list(groups.values());rng=np.random.default_rng(20261117);samples=[]
    for _ in range(10000):
        chosen=[values[i] for i in rng.integers(0,len(values),len(values))]
        samples.append(sum(map(sum,chosen))/sum(map(len,chosen)))
    return {'ndcg10_delta':sum(map(sum,values))/len(rows),'recall10_delta':sum(recalls)/len(rows),
        'cluster_bootstrap_ci95':np.quantile(samples,[.025,.975]).tolist(),'clusters':len(values)}

def score(e):
    config=read(e.out/'frozen-policy.json');check(e,config);complete=read(e.out/'predictions-complete.json')
    if complete['frozen_policy_sha256']!=sha(e.out/'frozen-policy.json'):raise ValueError('policy changed')
    for split,digest in complete['predictions_sha256'].items():
        if sha(e.out/(split+'-predictions.json'))!=digest:raise ValueError('predictions changed')
    opened=e.out/'test-opened.json'
    if not opened.exists():write(opened,{**complete,'opened_utc':datetime.now(timezone.utc).isoformat()})
    protocol=read(e.seal/'seal.json');gate=protocol['gate'];summaries={}
    for split in SPLITS:
        rows=read(e.out/(split+'-predictions.json'));gold=e.gold(split);lang=rows[0]['language']
        metrics={m:aggregate(rows,gold,m) for m in rows[0]['rankings']}
        # A conservative family comparison: success must beat every fixed cheap
        # expert, including the strongest observed one, not merely a weaker
        # comparator picked on a differently distributed development mixture.
        best=max(CHEAP_ROUTES,key=lambda m:metrics[m]['ndcg10'])
        comparisons={m:comparison(rows,gold,m) for m in rows[0]['rankings'] if m!='routed'}
        dynamic=comparisons[best];floor=comparisons['legacy' if lang=='zh' else 'fixed32']
        margin=gate['chinese_vs_old_student_noninferiority_margin' if lang=='zh' else 'english_vs_fixed32_noninferiority_margin']
        checks={'gain_over_best_fixed_cheap':all(comparisons[m]['ndcg10_delta']>=gate['routed_minus_best_fixed_ranker_ndcg10_min'] for m in CHEAP_ROUTES),
            'gain_ci_above_zero':all(comparisons[m]['cluster_bootstrap_ci95'][0]>gate['paired_cluster_ci95_lower_min'] for m in CHEAP_ROUTES),
            'language_quality_floor':floor['ndcg10_delta']>=-margin,
            'recall_floor':min(*(comparisons[m]['recall10_delta'] for m in CHEAP_ROUTES),floor['recall10_delta'])>=-gate['recall_noninferiority_margin']}
        report={'queries':len(rows),'metrics':metrics,'comparisons':comparisons,'fixed_comparator':best,
            'development_selected_fixed_comparator':config['best_fixed_cheap_by_language'][lang],
            'checks':checks,'quality_gate_passed':all(checks.values()),'routes':dict(Counter(r['route'] for r in rows)),
            'mean_neural_pairs':sum(r['pairs'] for r in rows)/len(rows),'predictions_sha256':sha(e.out/(split+'-predictions.json')),
            'fresh_holdout':split in ('test_zh','test_en'),
            'gate_interpretation':'point quality floors plus clustered positive CI for dynamic gain; not a formal noninferiority test'}
        write(e.out/(split+'-report.json'),report);summaries[split]=report
        print({split:{k:v for k,v in report.items() if k not in ('comparisons',)}},flush=True)
    write(e.out/'quality-summary.json',summaries)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--stage',choices=['freeze','predict','score'],required=True);a=p.parse_args()
    {'freeze':freeze,'predict':predict,'score':score}[a.stage](Experiment(a.root))

if __name__=='__main__':main()
