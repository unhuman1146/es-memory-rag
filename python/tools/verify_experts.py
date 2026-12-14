"""Independent standard-library verification of immutable predictions and retrieval metrics."""
import argparse,hashlib,json,math,random
from collections import defaultdict
from pathlib import Path

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def score(ids,gold):
    assert len(ids)==len(set(ids))
    positions=[i for i,x in enumerate(ids[:10]) if x in gold]
    ideal=sum(1/math.log2(i+2) for i in range(min(len(gold),10)))
    return dict(ndcg10=sum(1/math.log2(i+2) for i in positions)/ideal,recall10=len(positions)/len(gold),
                mrr10=1/(positions[0]+1) if positions else 0.,hit10=float(bool(positions)))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    out=a.root/'runs/v242/evaluation';source=Path(__file__).resolve().parents[1]
    config=read(out/'frozen-policy.json');opened=read(out/'test-opened.json');complete=read(out/'predictions-complete.json')
    assert opened['frozen_policy_sha256']==complete['frozen_policy_sha256']==sha(out/'frozen-policy.json')
    assert complete['created_utc']<=opened['opened_utc']
    assert all(sha(source/name)==digest for name,digest in config['source_files'].items())
    protocol=read(a.root/'runs/v242/sealed/seal.json');allocation=protocol['character_allocation']
    for left in allocation:
        for right in allocation:
            if left!=right:assert not set(allocation[left])&set(allocation[right])
    for folder,digest in config['seals'].items():
        assert sha(a.root/folder/'seal.json')==digest
        for name,expected in read(a.root/folder/'seal.json')['files'].items():assert sha(a.root/folder/name)==expected
    results={}
    for split in config['splits']:
        folder=a.root/('runs/v242/sealed_external' if split=='external_en' else 'runs/v24/sealed' if split in ('old_en','regression_zh') else 'runs/v242/sealed')
        alias={'old_en':'test_external','regression_zh':'test_cn'}.get(split,split)
        queries={r['id']:r for r in read(folder/(alias+'.queries.json'))};gold=read(folder/(alias+'.gold.json'));corpora=read(folder/'corpora.json')
        rows=read(out/(split+'-predictions.json'));report=read(out/(split+'-report.json'))
        assert len(rows)==len(queries)==len(gold)==report['queries']
        assert {r['id'] for r in rows}==set(queries)
        assert sha(out/(split+'-predictions.json'))==opened['predictions_sha256'][split]==complete['predictions_sha256'][split]==report['predictions_sha256']
        metrics=defaultdict(lambda:defaultdict(float));groups=defaultdict(list)
        for r in rows:
            q=queries[r['id']];permitted={d['id'] for d in corpora[q['group']] if d['metadata']['turn']<q['cutoff']}
            assert set(gold[r['id']])<=permitted
            assert r['rankings']['routed']==r['selected_result'] and r['exact_online_execution']
            assert type(r['pairs']) is int and 0<=r['pairs']<=min(40,len(permitted))
            for method,ids in r['rankings'].items():
                assert set(ids)<=permitted
                for key,value in score(ids,gold[r['id']]).items():metrics[method][key]+=value/len(rows)
            groups[r['cluster']].append(score(r['rankings']['routed'],gold[r['id']])['ndcg10']-
                score(r['rankings'][report['fixed_comparator']],gold[r['id']])['ndcg10'])
        for method,values in metrics.items():
            for key,value in values.items():assert abs(value-report['metrics'][method][key])<1e-12,(split,method,key)
        rng=random.Random(739201);values=list(groups.values());samples=[]
        for _ in range(10000):
            selected=[rng.choice(values) for _ in values];samples.append(sum(map(sum,selected))/sum(map(len,selected)))
        samples.sort()
        results[split]={'queries':len(rows),'metrics_recomputed':True,'authorization_and_time_filter_verified':True,
            'clusters':len(groups),'independent_seed_gain_ci95':[samples[249],samples[9749]]}
    result={'version':'2.4.2','frozen_inputs_verified':True,'splits_character_disjoint':True,'all_predictions_precede_label_opening':True,'results':results}
    (out/'independent-verification.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
