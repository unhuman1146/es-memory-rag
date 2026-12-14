"""Independent artifact check: no imports from the evaluator or product."""
from pathlib import Path
import hashlib,json,math,random,statistics,argparse

PROJECT=Path(__file__).resolve().parents[1]
ROOT=None
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def metric(ids,truth):
    assert len(ids)==len(set(ids))
    truth=set(truth);hits=[n for n,identity in enumerate(ids[:10],1) if identity in truth]
    best=sum(1/math.log2(n+1) for n in range(1,min(10,len(truth))+1))
    return [sum(1/math.log2(n+1) for n in hits)/best,len(hits)/len(truth),
            1/min(hits) if hits else 0,float(bool(hits))]

def main():
    global ROOT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    ROOT=parser.parse_args().root.resolve()
    run=ROOT/'runs/evaluation';seal=read(ROOT/'runs/sealed/seal.json')
    report=read(run/'test-report.json');predictions=read(run/'test-predictions.json')
    policy=read(run/'frozen-policy.json');gold=read(ROOT/'runs/sealed/test.gold.json')
    queries=read(ROOT/'runs/sealed/test.queries.json');queries={x['id']:x for x in queries}
    assert len(predictions)==len(queries)==349
    assert {p['id'] for p in predictions}==set(queries)==set(gold)
    groups={k:set(v) for k,v in seal['groups'].items()}
    assert not (groups['train']&groups['dev'] or groups['train']&groups['test'] or groups['dev']&groups['test'])
    assert sha(run/'frozen-policy.json')==report['frozen_policy_sha256']
    assert sha(run/'test-predictions.json')==report['predictions_sha256']
    assert sha(ROOT/'runs/sealed/seal.json')==report['seal_sha256']
    assert all(sha(PROJECT/p)==digest for p,digest in report['source_files'].items())
    assert (run/'frozen-policy.json').stat().st_mtime < (run/'test-predictions.json').stat().st_mtime <= (run/'test-report.json').stat().st_mtime
    contexts=read(ROOT/'data/groupassist/dataset/contexts.json')
    metrics={r:[] for r in report['metrics']};deltas={g:[] for g in groups['test']}
    for row in predictions:
        q=queries[row['id']]
        allowed={f"{q['group']}:{int(m[0])}" for m in contexts[q['group']] if int(m[0])<q['cutoff'] and str(m[2]).strip()}
        assert set(gold[row['id']])<=allowed
        for route,ranking in row['rankings'].items():
            assert len(ranking)<=32 and set(ranking)<=allowed
            metrics[route].append(metric(ranking,gold[row['id']]))
        for ranking in row['candidate64'].values():assert len(ranking)<=64 and set(ranking)<=allowed
        utilities=[sum(x*w[j] for x,w in zip(row['features'],policy['policy']['weights'])) for j in range(3)]
        best=max(range(3),key=utilities.__getitem__)
        if utilities[best]-utilities[0]<policy['policy']['gain_margin']:best=0
        assert row['chosen_route']==policy['policy']['routes'][best]
        assert row['rankings']['routed']==row['rankings'][row['chosen_route']]
        deltas[q['group']].append(metrics['routed'][-1][0]-metrics['hybrid'][-1][0])
    errors=[]
    for route,values in metrics.items():
        for i,name in enumerate(['ndcg10','recall10','mrr10','hit10']):
            errors.append(abs(statistics.mean(x[i] for x in values)-report['metrics'][route][name]))
    assert max(errors)<1e-12
    # Separate implementation and seed; the original interval remains primary.
    rng=random.Random(20261117);aggregates=[(sum(v),len(v)) for _,v in sorted(deltas.items())]
    sampled=[]
    for _ in range(10000):
        selected=[rng.choice(aggregates) for _ in aggregates]
        sampled.append(sum(x[0] for x in selected)/sum(x[1] for x in selected))
    sampled.sort();interval=[sampled[249],sampled[9749]]
    assert interval[0]>0
    result={'queries_verified':len(predictions),'group_disjointness_verified':True,
        'every_ranked_candidate_and_gold_precedes_query':True,'all_frozen_policy_choices_recomputed':True,
        'source_policy_predictions_and_seal_hashes_verified':True,
        'freeze_precedes_predictions_and_report':True,'max_independent_metric_error':max(errors),
        'independent_cluster_bootstrap':{'seed':20261117,'replicates':10000,'ci95':interval},
        'used_product_or_evaluator_imports':False,'quality_parameters_changed':False}
    (PROJECT/'benchmarks/real_memory_independent_check.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))

if __name__=='__main__':main()
