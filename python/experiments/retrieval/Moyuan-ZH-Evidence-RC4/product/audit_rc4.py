"""Independent audit of freeze ordering, question scope, token counts, quality and latency."""
from collections import Counter
import math
import statistics
import numpy as np
from support import *
from datetime import datetime
from source import locomo

def nd_rc(ids,gold):
    gains=[1/math.log2(i+2) for i in range(10)]
    return (sum(d for i,d in zip(ids,gains) if i in gold)/sum(gains[:min(10,len(gold))]),len(set(ids)&gold)/len(gold))

def main():
    plan=read(LOG/'protocol.json');freeze=read(LOG/'frozen.json');comm=read(LOG/'committed.json')
    local=read(LOG/'local-split.json');ext=read(LOG/'external-split.json')
    assert max(local['utc'],ext['utc'])<=plan['utc']<=freeze['utc']<=comm['utc']
    assert comm['sha']==sha(LOG/'rankings.gz') and comm['freeze']==sha(LOG/'frozen.json')
    assert plan['split']==[sha(LOG/'local-split.json'),sha(LOG/'external-split.json')] and freeze['protocol']==sha(LOG/'protocol.json')
    assert all(sha(ROOT/'product'/n)==h for n,h in plan['code'].items())
    assert plan['pool_hash']==sha(RC2/'product/moyuan_budget_router.py') and plan['diagnosis']==sha(LOG/'misses.json')
    for tag in (local,ext):
        assert all(sha(TMP/n)==h for n,h in tag['hashes'].items())
    for name,h in read(SEAL/'seal.json')['files'].items():
        if name.startswith(('corpora','dev_zh','test_zh')):assert sha(SEAL/name)==h
    assert all(sha(Path(p))==h for p,h in local['old_sources'].items())
    amendment=read(LOG/'external-correction.json');supplement=read(LOG/'external-correction-protocol.json')
    assert supplement['original_split']==sha(LOG/'external-split.json') and supplement['original_protocol']==sha(LOG/'protocol.json')
    assert supplement['frozen']==sha(LOG/'frozen.json') and supplement['script']==sha(ROOT/'product/continue_rc4.py')
    assert freeze['utc']<=supplement['utc']<=amendment['utc']<=comm['utc']
    assert amendment['plan']==sha(LOG/'external-correction-protocol.json') and comm['external_correction']==sha(LOG/'external-correction.json')
    assert amendment['effective_split']==sha(LOG/'external-v2/external-split.json')
    assert all(sha(TMP/'external-v2'/n)==h for n,h in read(LOG/'external-v2/external-split.json')['hashes'].items())
    old=readzip(TMP/'external.gz')['corpus']
    data=readzip(TMP/'local-input.gz');extra=readzip(TMP/'external-v2/external.gz')
    replaced={g for g,items in old.items() if len({d['id'] for d in items})!=len(items)}
    assert replaced==set(amendment['removed'])==set(old)-set(extra['corpus']) and len(replaced)==1
    assert all(old[g]==extra['corpus'][g] for g in old.keys()&extra['corpus'].keys())
    gold={**readzip(TMP/'local-gold.gz'),**readzip(TMP/'external-v2/external-gold.gz')}
    qs={q['id']:q for q in data['test']+extra['test']}
    oldloc={r['id'] for r in readzip(RC3/'logs/rankings.gz') if r['source']=='locomo'}
    _,qmap,tags=locomo()
    def turns(ids):return {(qmap[k]['group'],v[0]) for k in ids for v in tags[k]['turns']}
    newloc={k for k,q in qs.items() if q['source']=='locomo'}
    assert not oldloc&newloc and not turns(oldloc)&turns(newloc)
    assert not {normalized(qmap[k]['query']) for k in oldloc}&{normalized(q['query']) for q in qs.values()}
    oldlife=set()
    for path in local['old_sources']:
        entry=read(Path(path))
        field=next(key for key in ('samples','sample','sample_ids') if key in entry)
        oldlife.update(i for group in entry[field].values() for i in group)
    def pairs(used):
        return {q['pair_id'] for phase in ('dev','test') for lang in ('zh','en') for q in read(SEAL/f'{phase}_{lang}.queries.json') if q['id'] in used}
    newlife={k for k,q in qs.items() if q['source']=='life'}
    assert not oldlife&newlife and not pairs(oldlife)&pairs(newlife)
    assert len(extra['corpus'])==len(extra['test'])==48
    def minute(value):return datetime.strptime(value[:10]+' '+value[-5:],'%Y/%m/%d %H:%M')
    for q in extra['test']:
        for d in extra['corpus'][q['group']]:
            assert minute(d['text'].splitlines()[0])<=minute(q['question_date'])
            assert len(d['id'])==32 and all(ch in '0123456789abcdef' for ch in d['id'])
            assert set(d)=={'id','text','metadata'} and set(d['metadata'])=={'owner','session','thread','speaker','turn','chronological'}
    corpus=read(SEAL/'corpora.json');corpus.update(data['corpus']);corpus.update(extra['corpus'])
    rows=readzip(LOG/'rankings.gz')
    assert len(rows)==len(qs)==len(set(r['id'] for r in rows))==len({normalized(q['query']) for q in qs.values()})
    totals=Counter();moves={}
    for row in rows:
        q=qs[row['id']]
        scope={d['id'] for d in corpus[q['group']] if d['metadata'].get('owner',q['group'])==q['group'] and d['metadata']['turn']<q['cutoff']}
        assert len(scope)==row['visible'] and gold[q['id']] and set(gold[q['id']])<=scope
        for arm in ('token','pool16','rc3'):
            if arm not in row:continue
            e=row[arm];assert len(e['ids'])==len(set(e['ids']))<=10 and set(e['ids'])<=scope and e['tokens']>=0 and e['ms']>0
        if row['kind']=='undated':
            tr=row['token']['trace'];assert tr['padded_tokens']==row['token']['tokens']<=tr['budget']
            assert row['pool16']['pairs']==16 and tr['shared_prefix'] and tr['passage_tokens']<=tr['source_tokens'] and tr['pairs']==row['token']['pairs']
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
        'fresh_loCoMo_gold_turn_overlap':0,'life_prior_pair_overlap':0,'longmem_exact_minute_cutoff_checked':48,'metrics_bootstrap_recomputed':True,'models_verified':True,'same_pool_code_verified':True,'scope_and_question_disjointness':True,'movements':moves})
    # Keep only public evidence identifiers alongside the rankings so quality can be checked after cleanup.
    save(LOG/'audited-gold.gz',gold)
    print('independently verified',len(rows),flush=True)
if __name__=='__main__':main()
