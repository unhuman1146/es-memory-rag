"""Independent standard-library metric/integrity audit after holdout opening."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random


def read(path):return json.loads(path.read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def score(ids,gold):
    assert len(ids)==len(set(ids)), 'duplicate prediction'
    positions=[i for i,x in enumerate(ids[:10]) if x in gold]
    ideal=sum(1/math.log2(i+2) for i in range(min(len(gold),10)))
    return {'ndcg10':sum(1/math.log2(i+2) for i in positions)/ideal,
            'recall10':len(positions)/len(gold),'mrr10':1/(positions[0]+1) if positions else 0,
            'hit10':float(bool(positions))}


def cluster_ci(deltas):
    rng=random.Random(739201);groups=list(deltas);samples=[]
    for _ in range(10000):
        selected=[deltas[rng.choice(groups)] for _ in groups]
        samples.append(sum(sum(v) for v in selected)/sum(len(v) for v in selected))
    samples.sort();return [samples[249],samples[9749]]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);args=p.parse_args()
    seal=args.root/'runs/v24/sealed';out=args.root/'runs/v24/evaluation';source=Path(__file__).resolve().parents[1]
    protocol=read(seal/'seal.json');freeze=read(out/'frozen-policy.json');opened=read(out/'test-opened.json')
    assert freeze['seal_sha256']==sha(seal/'seal.json')
    assert opened['frozen_policy_sha256']==sha(out/'frozen-policy.json')
    assert all(sha(seal/name)==digest for name,digest in protocol['files'].items())
    assert all(sha(source/name)==digest for name,digest in freeze['source_files'].items())
    corpora=read(seal/'corpora.json');report={}
    train_groups=set(protocol['groups']['train']);dev_groups=set(protocol['groups']['dev'])
    assert not train_groups & dev_groups
    for split in ('test_cn','test_external'):
        queries={q['id']:q for q in read(seal/(split+'.queries.json'))};gold=read(seal/(split+'.gold.json'))
        rows=read(out/(split+'-predictions.json'));published=read(out/(split+'-report.json'))
        assert len(rows)==len(queries)==len(gold)==published['queries']
        assert {r['id'] for r in rows}==set(queries)
        assert sha(out/(split+'-predictions.json'))==opened['predictions_sha256'][split]==published['predictions_sha256']
        assert not (set(q['group'] for q in queries.values()) & (train_groups|dev_groups))
        # Derive external connected components independently from actual speakers.
        groups=sorted({q['group'] for q in queries.values()});parent={g:g for g in groups}
        def root(g):
            while parent[g]!=g:g=parent[g]
            return g
        if split=='test_external':
            speakers={g:{d['metadata']['speaker'].casefold() for d in corpora[g]} for g in groups}
            for a in groups:
                for b in groups:
                    if speakers[a]&speakers[b]:parent[root(a)]=root(b)
        metrics=defaultdict(lambda:defaultdict(float));deltas=defaultdict(list)
        for row in rows:
            query=queries[row['id']];allowed={d['id'] for d in corpora[query['group']] if d['metadata']['turn']<query['cutoff']}
            assert set(gold[row['id']])<=allowed
            assert row['rankings']['routed']==row['rankings']['cascade'+str(row['budget'])]
            for method,ids in row['rankings'].items():
                assert set(ids)<=allowed
                for key,value in score(ids,set(gold[row['id']])).items():metrics[method][key]+=value/len(rows)
            a=score(row['rankings']['routed'],gold[row['id']])['ndcg10'];b=score(row['rankings']['fixed32'],gold[row['id']])['ndcg10']
            deltas[root(query['group'])].append(a-b)
        for method,values in metrics.items():
            for key,value in values.items():assert abs(value-published['metrics'][method][key])<1e-12,(method,key)
        assert len(deltas)==published['routed_vs_fixed32']['groups']
        report[split]={'queries_checked':len(rows),'all_rankings_authorized_and_pre_cutoff':True,
            'all_metrics_independently_recomputed':True,'cluster_count':len(deltas),
            'independent_seed_ci95_vs_fixed32':cluster_ci(deltas)}
    report['frozen_source_and_dataset_hashes_verified']=True
    report['old_2_3_0_artifacts_unchanged']=None
    output=out/'independent-verification.json';output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
