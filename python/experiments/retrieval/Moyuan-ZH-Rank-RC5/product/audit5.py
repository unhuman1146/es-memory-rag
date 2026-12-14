"""Independently recompute metrics from committed IDs, judgments and measured elapsed times."""
from collections import Counter
import math
import numpy as np
from env5 import *
def scores(ids,g):
    gains=[1/math.log2(j+2) for j in range(10)];g=set(g)
    return [sum(x for k,x in zip(ids,gains) if k in g)/sum(gains[:min(10,len(g))]),len(set(ids)&g)/len(g)]
def main():
    plan=read(LOG/'ready.json');split=read(LOG/'split.json');locked=read(LOG/'locked.json');commit=read(LOG/'committed.json')
    assert split['utc']<=read(LOG/'protocol.json')['utc']<=plan['utc']<=commit['utc'] and locked['utc']<=plan['utc']
    assert sha(LOG/'rankings.gz')==commit['sha'] and sha(LOG/'locked.json')==commit['freeze']==plan['freeze']
    assert sha(LOG/'protocol.json')==plan['protocol'] and commit['ready']==sha(LOG/'ready.json')
    for k,v in plan['code'].items():assert sha(ROOT/'product'/k)==v
    assert sha(RC2/'product/moyuan_budget_router.py')==read(LOG/'protocol.json')['pool']
    rows=readzip(LOG/'rankings.gz');gold=readzip(LOG/'gold.gz');results=read(LOG/'results.json')
    assert fingerprint(gold)==split['hashes']['gold'] and len(rows)==len(gold)==len(split['ids'])
    assert {r['id'] for r in rows}==set(split['ids'])==set(gold)
    prev={r['id'] for r in readzip(RC4/'logs/rankings.gz')}|{r['id'] for r in readzip(RC3/'logs/rankings.gz')}
    assert not prev&set(gold) and split['old_locomo_annotated_turn_overlap']==0
    moves={};routes=Counter();guards=0
    for r in rows:
        if r['kind']=='undated':
            tr=r['token']['trace'];routes[r['source']+'_'+tr['kind']]+=1
            assert len(r['pool_sha'])==64 and tr['probe_count']==r['pool16']['pairs']==16 and tr['excerpt_tokens']<=r['token']['tokens']
            guards+=bool(tr.get('whole_record_check'))
        for a in ('token','rc4','pool16'):
            if a in r:assert 0<len(r[a]['ids'])==len(set(r[a]['ids']))<=10 and r[a]['ms']>0 and r[a]['tokens']>=0 and len(r['scope_sha'])==64
    for key,v in results.items():
        src,kind=key.split('_');sub=[r for r in rows if r['source']==src and (kind=='all' or r['kind']==kind)]
        qualities={};lat={}
        for arm,stat in v['arms'].items():
            qualities[arm]=np.array([scores(r[arm]['ids'],gold[r['id']]) for r in sub]);lat[arm]=np.array([r[arm]['ms'] for r in sub])
            assert np.allclose(qualities[arm].mean(axis=0),[stat['ndcg'],stat['recall']],atol=1e-12)
            assert abs(np.quantile(lat[arm],.95)-stat['p95'])<1e-8
        for arm,d in v['delta'].items():
            diff=qualities['token']-qualities[arm];groups=sorted({r['group'] for r in sub})
            ix=[np.array([i for i,r in enumerate(sub) if r['group']==g]) for g in groups]
            rng=np.random.default_rng(261126);samples=rng.integers(0,len(groups),(5000,len(groups)));boot=[];lag=[]
            for sel in samples:
                ind=np.concatenate([ix[j] for j in sel]);boot.append(diff[ind].mean(axis=0));lag.append(np.quantile(lat['token'][ind],.95)-np.quantile(lat[arm][ind],.95))
            ci=np.quantile(boot,[.025,.975],axis=0)
            assert np.allclose(ci[:,0],d['ndcg_ci']) and np.allclose(ci[:,1],d['recall_ci']) and np.allclose(np.quantile(lag,[.025,.975]),d['p95_ci'])
            moves.setdefault(key,{})[arm]={'gained':sum(len((set(r['token']['ids'])-set(r[arm]['ids']))&set(gold[r['id']])) for r in sub),
               'lost':sum(len((set(r[arm]['ids'])-set(r['token']['ids']))&set(gold[r['id']])) for r in sub),
               'win':int((diff[:,0]>1e-12).sum()),'tie':int((np.abs(diff[:,0])<=1e-12).sum()),'loss':int((diff[:,0]<-1e-12).sum())}
    old=readzip(LOG/'longmem-replay.gz');assert len(old)==48
    assert locked['identical_old_lme']==sum(r['old_equal'] for r in old)
    assert all(r['rc5']<=10 for r in read(LOG/'final-replay.json'))
    prior=load_file('prior_cluster_analysis',RC3/'product/experiment.py')
    broad=[dict(r,group=r['group'].rsplit('|',1)[0]) for r in rows if r['source']=='timl']
    world=prior.paired(broad,gold,'pool16')
    save(LOG/'audit.json',{'n':len(rows),'blind_hash_checked':True,'same_pool_assertions':sum(routes.values()),'routes':dict(routes),'second_pass_count':guards,'movements':moves,'independently_recomputed_bootstrap_draws':5000,'timl_world_cluster':world})
    print('verified',len(rows),flush=True)
if __name__=='__main__':main()
