"""Recompute top-ten quality and timing independently using source scope and evidence."""
import collections
import hashlib
import math
import statistics
from data import LOG,PRIOR,ROOT,TMP,SEAL,read,readzip,sha,save,normalized
from pathlib import Path
import numpy as np

def percentile(order,p):
    order=sorted(order);where=(len(order)-1)*p
    low=math.floor(where);res=where-low
    return order[low]*(1-res)+order[math.ceil(where)]*res

def score(ids,want):
    ideal=sum(1/math.log2(i+2) for i in range(min(len(want),10)))
    return sum(1/math.log2(pos+2) for pos,x in enumerate(ids[:10]) if x in want)/ideal,len(set(ids[:10])&want)/len(want)

def main():
    split=read(LOG/'split.json');manifest=read(PRIOR/'SHA256SUMS.json')
    assert all(sha(PRIOR/n)==h for n,h in manifest.items())
    source=read(SEAL/'seal.json')['files']
    assert all(sha(SEAL/n)==h for n,h in source.items() if n in ('corpora.json','dev_zh.queries.json','test_zh.queries.json','test_en.queries.json','test_zh.gold.json','test_en.gold.json','dev_zh.gold.json'))
    protocol=read(LOG/'protocol.json');freeze=read(LOG/'frozen.json');committed=read(LOG/'committed.json')
    assert all(sha(ROOT/'product'/n)==h for n,h in freeze['inputs'].items())
    assert protocol['utc']<=freeze['utc']<=committed['utc'] and sha(LOG/'frozen.json')==committed['frozen']
    assert protocol['split']==freeze['split']==sha(LOG/'split.json') and sha(LOG/'rankings.json.gz')==committed['sha']
    assert all(sha(TMP/f)==h for f,h in split['hashes'].items())
    data=readzip(TMP/'inputs.json.gz');gold=readzip(TMP/'test-gold.json.gz');rows=readzip(LOG/'rankings.json.gz')
    corpora=read(SEAL/'corpora.json');corpora.update(data['docs'])
    qs={q['id']:q for q in data['items']['test']}
    dev_prompts={normalized(q['query']) for q in data['items']['dev']}
    blind_prompts={normalized(q['query']) for q in qs.values()}
    before=read(PRIOR/'logs/split.json');old=set().union(*map(set,before['worlds'].values()))
    assert not set(split['worlds']['test'])&(old|set(split['worlds']['dev']))
    assert len(rows)==len(qs)==len({r['id'] for r in rows})==len(blind_prompts)
    assert not dev_prompts&blind_prompts and set(qs)==set(gold)
    lookup={}
    for r in rows:
        q=qs[r['id']];docs=corpora[q['group']]
        if q['src']=='world':
            assert all(d['metadata']['speaker'] and d['text'].split('\n',1)[1].startswith(d['metadata']['speaker']+': ') for d in docs)
            ids={d['id'] for d in docs if d['metadata']['owner']==q['group'] and d['metadata']['thread']==q['thread'] and d['metadata']['turn']<=q['cutoff']}
        else:
            ids={d['id'] for d in docs if d['metadata'].get('owner',q['group'])==q['group'] and d['metadata']['turn']<q['cutoff']}
        assert len(ids)==r['visible'] and set(gold[q['id']])<=ids
        for arm in ('new','fixed16','previous','hybrid','same_pool16'):
            if arm not in r:continue
            v=r[arm];assert len(v['ids'])==len(set(v['ids']))<=10 and set(v['ids'])<=ids and v['ms']>0
            lookup[r['id'],arm]=score(v['ids'],set(gold[r['id']]))
        if r['new']['route'].startswith('zh_budget_'):
            cap=int(r['new']['route'].rsplit('_',1)[1]);assert cap in (4,8,16)
            assert r['new']['pairs']==min(cap,r['visible'])
    results=read(LOG/'results.json')
    selections={'world_undated':lambda r:r['source']=='world' and r['kind']=='undated','world_dated':lambda r:r['source']=='world' and r['kind']=='date',
        'long_undated':lambda r:r['source']=='long','long_dated':lambda r:r['source']=='date','long_mixed':lambda r:r['source'] in ('long','date'),
        'english':lambda r:r['source']=='english','small_hard':lambda r:r['source']=='world' and r['kind']=='undated' and r['new']['confidence']<freeze['policy']['medium']}
    movements={}
    for panel,stats in results.items():
        sub=[r for r in rows if selections[panel](r)]
        for arm,v in stats['arms'].items():
            a=[lookup[r['id'],arm] for r in sub];lat=[r[arm]['ms'] for r in sub]
            assert len(sub)==v['n'] and abs(statistics.mean(x for x,y in a)-v['ndcg'])<1e-12 and abs(statistics.mean(y for x,y in a)-v['recall'])<1e-12
            assert abs(statistics.median(lat)-v['median'])<1e-7 and abs(percentile(lat,.95)-v['p95'])<1e-7
        for other,d in stats['diff'].items():
            per=collections.defaultdict(list)
            for r in sub:per[r['group']].append(lookup[r['id'],'new'][0]-lookup[r['id'],other][0])
            sums=np.array([sum(v) for v in per.values()]);ns=np.array([len(v) for v in per.values()])
            draws=np.random.default_rng(48117).integers(0,len(ns),size=(10000,len(ns)))
            ci=np.quantile(sums[draws].sum(axis=1)/ns[draws].sum(axis=1),[.025,.975])
            assert np.allclose(ci,d['ci95']) and abs(sums.sum()/ns.sum()-d['delta'])<1e-12
            deltas=[lookup[r['id'],'new'][0]-lookup[r['id'],other][0] for r in sub]
            gained=sum(len((set(r['new']['ids'])-set(r[other]['ids']))&set(gold[r['id']])) for r in sub)
            lost=sum(len((set(r[other]['ids'])-set(r['new']['ids']))&set(gold[r['id']])) for r in sub)
            movements.setdefault(panel,{})[other]={'wins':sum(v>1e-12 for v in deltas),'ties':sum(abs(v)<=1e-12 for v in deltas),
                    'losses':sum(v < -1e-12 for v in deltas),'new_evidence_entries':gained,'lost_evidence_entries':lost}
    save(LOG/'rank-movements.json',movements)
    models={}
    for name,v in read(PRIOR/'logs/model-manifests.json').items():
        p=Path('D:/moyuan-next-20261116/models')/name
        assert sha(p/'asset-manifest.json')==v['manifest_sha256']
        for n,m in read(p/'asset-manifest.json')['files'].items():assert sha(p/n)==m['sha256']
        models[name]=v['revision']
    save(LOG/'audit.json',{'queries':len(rows),'old_world_overlap':0,'normalized_dev_test_prompt_overlap':0,'scope_cutoff_all_arms':True,
        'rank_prediction_commit_before_scoring':True,'metrics_and_bootstrap_recomputed':True,'models_verified':models,
        'prior_files_verified':len(manifest),'n_panels':len(results)})
    print('independent audit',len(rows),len(results),flush=True)
if __name__=='__main__':main()
