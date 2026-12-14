"""Independent audit of freeze ordering, question scope, token counts, quality and latency."""
from collections import Counter
import math
import statistics
import numpy as np
from holdout import ROOT,TMP,LOG,RC2,SEAL,HOME,read,readzip,save,sha,normalized

def nd_rc(ids,gold):
    gains=[1/math.log2(i+2) for i in range(10)]
    return (sum(d for i,d in zip(ids,gains) if i in gold)/sum(gains[:min(10,len(gold))]),len(set(ids)&gold)/len(gold))

def main():
    plan=read(LOG/'protocol.json');freeze=read(LOG/'frozen.json');comm=read(LOG/'committed.json');split=read(LOG/'split.json')
    assert plan['utc']<=freeze['utc']<=comm['utc'] and comm['sha']==sha(LOG/'rankings.gz') and comm['freeze']==sha(LOG/'frozen.json')
    assert plan['split']==sha(LOG/'split.json') and freeze['protocol']==sha(LOG/'protocol.json') and all(sha(ROOT/'product'/n)==h for n,h in plan['code'].items())
    assert plan['pool']==sha(RC2/'product/moyuan_budget_router.py')
    assert sha(SEAL/'seal.json')==split['life_seal']
    for name,h in read(SEAL/'seal.json')['files'].items():
        if name.startswith(('corpora','dev_zh','test_zh')):assert sha(SEAL/name)==h
    assert all(sha(TMP/n)==h for n,h in split['inputs'].items())
    for path,h in split['earlier_sample_files'].items():
        from pathlib import Path
        assert sha(Path(path))==h
    data=readzip(TMP/'inputs.gz');gold=readzip(TMP/'test-gold.gz')
    qs={q['id']:q for q in data['items']['test']};dev=data['items']['dev']
    assert not {q['group'] for q in dev}&{q['group'] for q in qs.values()}
    assert not {normalized(q['query']) for q in dev}&{normalized(q['query']) for q in qs.values()}
    corpus=read(SEAL/'corpora.json');corpus.update(data['external'])
    rows=readzip(LOG/'rankings.gz')
    assert len(rows)==len(qs)==len(set(r['id'] for r in rows))==len({normalized(q['query']) for q in qs.values()})
    totals=Counter();moves={}
    for row in rows:
        q=qs[row['id']]
        scope={d['id'] for d in corpus[q['group']] if d['metadata'].get('owner',q['group'])==q['group'] and d['metadata']['turn']<q['cutoff']}
        assert len(scope)==row['visible'] and gold[q['id']] and set(gold[q['id']])<=scope
        for arm in ('token','fixed','pool16','rc2'):
            if arm not in row:continue
            e=row[arm];assert len(e['ids'])==len(set(e['ids']))<=10 and set(e['ids'])<=scope and e['tokens']>=0 and e['ms']>0
        if row['kind']=='undated':
            tr=row['token']['trace'];assert tr['padded_tokens']==row['token']['tokens']<=tr['budget']
            assert tr['real_tokens']<=tr['padded_tokens'] and tr['passage_tokens']<=tr['source_tokens'] and tr['pairs']==row['token']['pairs']
            totals['token_limited_queries']+=1
    results=read(LOG/'results.json')
    for key,v in results.items():
        src,kind=key.split('_');sub=[r for r in rows if r['source']==src and (kind=='all' or r['kind']==kind)]
        for arm,s in v['arms'].items():
            vals=[nd_rc(r[arm]['ids'],set(gold[r['id']])) for r in sub]
            assert np.allclose(np.mean(vals,axis=0),[s['ndcg'],s['recall']],atol=1e-12)
            assert abs(np.quantile([r[arm]['ms'] for r in sub],.95)-s['p95'])<1e-8
        for arm,delta in v['delta'].items():
            diffs=np.array([np.subtract(nd_rc(r['token']['ids'],set(gold[r['id']])),nd_rc(r[arm]['ids'],set(gold[r['id']]))) for r in sub])
            groups=sorted({r['group'] for r in sub});indices=[np.array([j for j,r in enumerate(sub) if r['group']==g]) for g in groups]
            samples=np.random.default_rng(261126).integers(0,len(groups),size=(5000,len(groups)))
            bootstrap=[];latency=[]
            x=np.array([r['token']['ms'] for r in sub]);y=np.array([r[arm]['ms'] for r in sub])
            for ss in samples:
                ix=np.concatenate([indices[i] for i in ss]);bootstrap.append(diffs[ix].mean(axis=0));latency.append(np.quantile(x[ix],.95)-np.quantile(y[ix],.95))
            interval=np.quantile(bootstrap,[.025,.975],axis=0)
            assert np.allclose(interval[:,0],delta['ndcg_ci']) and np.allclose(interval[:,1],delta['recall_ci'])
            assert np.allclose(np.quantile(latency,[.025,.975]),delta['p95_ci'])
            moves.setdefault(key,{})[arm]={'better':int((diffs[:,0]>1e-12).sum()),'same':int((np.abs(diffs[:,0])<=1e-12).sum()),'worse':int((diffs[:,0]<-1e-12).sum()),
                'gained':sum(len(set(gold[r['id']])&(set(r['token']['ids'])-set(r[arm]['ids']))) for r in sub),
                'lost':sum(len(set(gold[r['id']])&(set(r[arm]['ids'])-set(r['token']['ids']))) for r in sub)}
    import pathlib
    manifests=read(RC2.parent/'Moyuan-ZH-Routing-20261125/logs/model-manifests.json')
    for name,m in manifests.items():
        d=HOME/'models'/name
        assert sha(d/'asset-manifest.json')==m['manifest_sha256'] and all(sha(d/n)==v['sha256'] for n,v in read(d/'asset-manifest.json')['files'].items())
    save(LOG/'audit.json',{'queries':len(rows),'dated':len(rows)-totals['token_limited_queries'],'neural_budget_verified':totals['token_limited_queries'],
        'metrics_bootstrap_recomputed':True,'models_verified':True,'same_pool_code_verified':True,'scope_and_question_disjointness':True,'movements':moves})
    print('independently verified',len(rows),flush=True)
if __name__=='__main__':main()
