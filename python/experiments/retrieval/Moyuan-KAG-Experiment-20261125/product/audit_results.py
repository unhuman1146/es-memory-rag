"""Independently audit committed rankings, permission/time scope, quality and latency."""
from collections import Counter
from math import log2
from random import Random
from statistics import mean
from experiment_common import ROOT,LOG,SEAL,TMP,read,sha,write
def quantile(data,p):
    values=sorted(data);i=p*(len(values)-1);a=int(i)
    return values[a]+(values[min(len(values)-1,a+1)]-values[a])*(i-a)
def main():
    freeze=read(LOG/'freeze.json');commit=read(LOG/'predictions-committed.json');opened=read(LOG/'opened.json')
    assert opened['utc']>=commit['utc'] and opened['commit']==sha(LOG/'predictions-committed.json') and commit['freeze']==sha(LOG/'freeze.json')
    for name,h in freeze['inputs'].items():assert sha(ROOT/'product'/name)==h
    manifest=read(SEAL/'seal.json')['files']
    for name in ('corpora.json','test_zh.queries.json','test_en.queries.json'):
        assert sha(SEAL/name)==manifest[name]
    dataset=read(SEAL/'corpora.json');dataset.update(read(TMP/'challenge-docs.json'))
    queries={q['id']:q for lang in ['zh','en'] for q in read(SEAL/f'test_{lang}.queries.json')}
    queries.update({q['id']:q for group in read(TMP/'challenge-queries.json').values() for q in group})
    gold={}
    for lang in ('zh','en'):
        f=SEAL/f'test_{lang}.gold.json';assert sha(f)==manifest[f.name]
        gold.update(read(f))
    chosen_by_language={lang:{queries[q]['pair_id'] for group,ids in freeze['sample_ids'].items()
                              for q in ids if queries[q]['language']==lang} for lang in ('zh','en')}
    assert chosen_by_language['zh']==chosen_by_language['en'] and len(chosen_by_language['en'])==192
    diagnostic=read(TMP/'challenge-gold.json')
    result=read(LOG/'retrieval-results.json');records=[];maxpairs=0;normal_same=0
    for k,h in commit['hashes'].items():
        assert sha(LOG/k)==h
        rows=read(LOG/k);docs={d['id']:d for d in dataset[rows[0]['group']]}
        assert len(rows)==len({r['id'] for r in rows})
        for r in rows:
            q=queries[r['id']]
            for arm,v in r['arms'].items():
                assert len(v['ids'])==len(set(v['ids']))<=10
                if arm=='fixed16':assert v['route']=='probe16' and v['pairs']<=16
                for doc in v['ids']:
                    m=docs[doc]['metadata'];assert m['turn']<q['cutoff'] and m.get('owner',q['group'])==q['group']
                if arm=='kag_cap' and q['language']=='en':maxpairs=max(maxpairs,v['pairs'])
            if r['group'].startswith('lifebench') and r['arms']['kag']['ids']==r['arms']['dynamic']['ids']:normal_same+=1
        records.extend(rows)
    assert maxpairs<=16 and len(records)==496
    for kind,summary in result['diagnostic'].items():
        cases=[(r,diagnostic[r['id']]['evidence']) for r in records if diagnostic.get(r['id'],{}).get('kind')==kind]
        assert len(cases)==summary['n']==16
        for arm in freeze['arms']:
            values=summary[arm]
            for k in (2,10):
                assert sum(bool(e) and set(e)<=set(r['arms'][arm]['ids'][:k]) for r,e in cases)==values[f'full_at{k}']
            assert sum(not r['arms'][arm]['ids'] for r,_ in cases)==values['empty']
            assert sum(r['arms'][arm]['route']=='proof' for r,_ in cases)==values['proofs']
    route_counts={}
    for lang in ('zh','en'):
        included=[r for r in records if r['language']==lang and r['id'] in gold]
        assert len(included)==192
        route_counts[lang]={arm:dict(Counter(r['arms'][arm]['route'] for r in included)) for arm in freeze['arms']}
        for arm in freeze['arms']:
            ndcg=[];recall=[];lat=[]
            for r in included:
                got=r['arms'][arm]['ids'];want=set(gold[r['id']]);discount=[1/log2(2+i) for i in range(10)]
                ndcg.append(sum(d for i,d in zip(got,discount) if i in want)/sum(discount[:len(want)]))
                recall.append(len(want.intersection(got))/len(want));lat.append(r['arms'][arm]['ms'])
            expected=result[lang]['arms'][arm]
            assert abs(mean(ndcg)-expected['ndcg'])<1e-12 and abs(mean(recall)-expected['recall'])<1e-12
            assert abs(quantile(lat,.95)-expected['p95_ms'])<1e-8
    english=[r for r in records if r['language']=='en' and r['id'] in gold]
    personas=sorted({r['cluster'] for r in english})
    grouped={p:[r for r in english if r['cluster']==p] for p in personas}
    rng=Random(247)
    reductions=[]
    for _ in range(2000):
        rows=[r for p in rng.choices(personas,k=len(personas)) for r in grouped[p]]
        old=quantile([r['arms']['dynamic']['ms'] for r in rows],.95)
        new=quantile([r['arms']['kag_cap']['ms'] for r in rows],.95)
        reductions.append(1-new/old)
    write(LOG/'independent-audit.json',{'rows':len(records),'arms':len(freeze['arms']),'ordering_verified':True,'authorized_all':True,
            'metrics_and_p95_match':True,'paired_ids_verified':192,'diagnostic_verified':112,
            'route_counts':route_counts,'descriptive_en_p95_reduction_interval':[quantile(reductions,.025),quantile(reductions,.975)],
            'max_english_candidate_pairs':maxpairs,'same_normal_top10_dynamic_kag':normal_same})
if __name__=='__main__':main()

