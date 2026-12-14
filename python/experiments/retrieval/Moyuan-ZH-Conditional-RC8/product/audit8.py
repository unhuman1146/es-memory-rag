"""Independently verify source identities, disjointness, all pairwise metrics, and the release gates."""
from env8 import *
import math,collections,numpy as np
def qualities(ids,ev):
    g=set(ev);d=[1/math.log2(k+2) for k in range(10)]
    return [sum(w for k,w in zip(ids,d) if k in g)/sum(d[:min(10,len(g))]),len(set(ids)&g)/len(g)]
def main():
    plan=read(LOG/'ready.json');split=read(LOG/'split.json');commit=read(LOG/'committed.json')
    assert max(split['utc'],read(LOG/'protocol.json')['utc'],read(LOG/'selected.json')['utc'])<=plan['utc']<=commit['utc']
    assert all(sha(ROOT/'product'/k)==v for k,v in plan['code'].items())
    assert all(sha(LOG/f)==plan[key] for f,key in [('selected.json','fit'),('split.json','split'),('protocol.json','protocol'),('regression.json','regression')])
    assert commit['ready']==sha(LOG/'ready.json') and commit['sha']==sha(LOG/'rankings.gz')
    rows=readzip(LOG/'rankings.gz');gold=readzip(LOG/'gold.gz');stats=read(LOG/'results.json')
    assert len(rows)==len(gold)==len(split['ids']) and {r['id'] for r in rows}==set(gold)==set(split['ids']) and fingerprint(gold)==split['hashes']['gold']
    older={r['id'] for root in (RC7,RC6,RC5,RC4,RC3) for r in readzip(root/'logs/rankings.gz')}
    for path in read(RC4/'logs/local-split.json')['old_sources']:
        obj=read(Path(path));key=next(k for k in ('samples','sample','sample_ids') if k in obj);older.update(k for group in obj[key].values() for k in group)
    for path in ('external-split.json','external-v2/external-split.json'):older.update(read(RC4/'logs'/path)['ids'])
    assert not older&set(gold)
    lq=[q for st in ('dev','test') for lg in ('en','zh') for q in read(SEAL/f'{st}_{lg}.queries.json')]
    pairs={q['pair_id'] for q in lq if q['id'] in older}
    assert not pairs&{q['pair_id'] for q in lq if q['id'] in gold}
    _,qs,det=src.locomo()
    def turns(ids):return {(qs[k]['group'],t[0]) for k in ids if k in qs for t in det[k]['turns']}
    assert not turns(gold)&turns(older)
    undated=[r for r in rows if r['kind']=='undated']
    assert all(len(r['pool_sha'])==64 and r['pool16']['pairs']==r['token']['trace']['probe_count']==16 for r in undated)
    assert all(len(r['scope_sha'])==64 and all(len(r[a]['ids'])==len(set(r[a]['ids'])) and 0<len(r[a]['ids'])<=10 for a in ('token','pool16','rc7') if a in r) for r in rows)
    prior_worlds={r['group'].rsplit('|',1)[0] for root in (RC5,RC6,RC7) for r in readzip(root/'logs/rankings.gz') if r['source']=='timl'}
    assert not prior_worlds&{r['group'].rsplit('|',1)[0] for r in rows if r['source']=='timl'}
    gates={};effects={};tails={};routes={}
    for key,res in stats.items():
        source,kind=key.split('_');sub=[r for r in rows if r['source']==source and (kind=='all' or r['kind']==kind)]
        groups=sorted({r['group'] for r in sub});ix=[np.array([i for i,r in enumerate(sub) if r['group']==g]) for g in groups]
        rng=np.random.default_rng(261126);draws=[np.concatenate([ix[i] for i in draw]) for draw in rng.integers(0,len(ix),(5000,len(ix)))]
        vals={};lat={};effects[key]={}
        for arm,a in res['arms'].items():
            vals[arm]=np.asarray([qualities(r[arm]['ids'],gold[r['id']]) for r in sub]);lat[arm]=np.array([r[arm]['ms'] for r in sub])
            assert np.allclose(vals[arm].mean(axis=0),[a['ndcg'],a['recall']]) and abs(np.quantile(lat[arm],.95)-a['p95'])<1e-7
        for arm,d in res['delta'].items():
            diff=vals['token']-vals[arm];ci=np.quantile([diff[ix].mean(axis=0) for ix in draws],[.025,.975],axis=0)
            assert np.allclose(ci[:,0],d['ndcg_ci']) and np.allclose(ci[:,1],d['recall_ci'])
            mem={k:0 for k in ('added','lost')};details=[]
            for r in sub:
                known=set(gold[r['id']]);a=set(r['token']['ids'])&known;b=set(r[arm]['ids'])&known
                mem['added']+=len(a-b);mem['lost']+=len(b-a)
                if a!=b:details.append({'id':r['id'],'added':sorted(a-b),'lost':sorted(b-a)})
            effects[key][arm]={'delta':diff.mean(axis=0).tolist(),'ndcg_ci':ci[:,0].tolist(),'recall_ci':ci[:,1].tolist(),**mem,'details':details}
            if kind=='undated' and arm=='pool16':
                gates[key+'_better_rank']=bool(ci[0,0]>0);gates[key+'_recall']=bool(diff[:,1].mean()>=-1e-12 and ci[0,1]>=-.01)
            if source=='locomo' and arm=='rc7':
                paired=np.quantile([np.quantile(lat['token'][ix],.95)-np.quantile(lat[arm][ix],.95) for ix in draws],[.025,.975])
                assert np.allclose(paired,d['p95_ci']);gates['locomo_faster']=bool(paired[1]<0 and res['arms']['token']['p95']<res['arms']['rc7']['p95'])
        if kind=='undated' and source in ('locomo','life'):gates[key+'_preserve_rank']=effects[key]['rc7']['delta'][0]>=-1e-12
        if source=='life' and kind in ('all','undated'):
            t={f:float(np.quantile([r['token'][f] for r in sub],.95)) for f in ('ms','repeat_ms','third_ms')}
            t['ci']=np.quantile([np.quantile(lat['token'][ix],.95) for ix in draws],[.025,.975]).tolist();tails[key]=t
            gates[key+'_latency']=max(t['ms'],t['repeat_ms'],t['third_ms'],t['ci'][1])<250
        if kind=='undated':
            routes[key]={'n':len(sub),'reread':sum(r['token']['trace']['reread'] for r in sub),'extra_pairs':sum(r['token']['trace']['extra_pairs'] for r in sub)}
    reg=read(LOG/'regression.json');guards=read(LOG/'guards.json');known=read(LOG/'case-views.json')
    assert len(guards)==15 and len(known)==3
    gates['recovered_three']=reg['recovered']==3;gates['kept_twelve']=reg['guards']==12
    hist=readzip(LOG/'longmem-replay.gz');assert len(hist)==176 and reg['longmem_count']==176
    assert np.allclose(np.mean([r['rc8'] for r in hist],axis=0),reg['longmem']['rc8'])
    gates['past_longmem']=reg['longmem_prior120']['rc8'][1]>=reg['longmem_prior120']['previous'][1]-1e-12
    l=effects['longmem_undated'];gates['new_longmem']=all(l[a]['delta'][1]>=-1e-12 for a in ('pool16','rc7'))
    gates['primary_sample']=all(stats[s+'_undated']['arms']['token']['n']>=25 for s in ('life','locomo','longmem'))
    gates['new_timl_world_available']='timl_undated' in stats
    zh={**read(SEAL/'dev_zh.gold.json'),**read(SEAL/'test_zh.gold.json')}
    past={e for q in lq if q['pair_id'] in pairs and q['id'] in zh for e in zh[q['id']]}
    newlife=[r for r in undated if r['source']=='life' and not past.intersection(gold[r['id']])]
    novel={a:np.mean([qualities(r[a]['ids'],gold[r['id']]) for r in newlife],axis=0).tolist() for a in ('token','rc7','pool16')} if newlife else {}
    save(LOG/'audit.json',{'n':len(rows),'same_pool':len(undated),'effects':effects,'tails':tails,'routes':routes,'gates':gates,'promote':all(gates.values()),'wholly_new_life':len(newlife),'novel_scores':novel})
    print('independent audit',len(rows),'promote',all(gates.values()),flush=True)
if __name__=='__main__':main()

