"""Audit the frozen predictions independently of the benchmark's grading routine."""
from env7 import *
import numpy as np,collections,math
def metric(ids,answers):
    hits=set(answers);disc=[1/math.log2(i+2) for i in range(10)]
    return [sum(w for x,w in zip(ids,disc) if x in hits)/sum(disc[:len(hits)]),len(set(ids)&hits)/len(hits)]
def main():
    plan=read(LOG/'ready.json');split=read(LOG/'split.json');commit=read(LOG/'committed.json')
    assert plan['utc']>=max(split['utc'],read(LOG/'protocol.json')['utc'],read(LOG/'selected.json')['utc']) and plan['utc']<=commit['utc']
    from reader_export7 import verify_sources
    verify_sources(ROOT,plan)
    assert plan['protocol']==sha(LOG/'protocol.json') and plan['split']==sha(LOG/'split.json') and plan['fit']==sha(LOG/'selected.json')
    assert commit['ready']==sha(LOG/'ready.json') and commit['sha']==sha(LOG/'rankings.gz')
    rows=readzip(LOG/'rankings.gz');gold=readzip(LOG/'gold.gz');result=read(LOG/'results.json')
    assert fingerprint(gold)==split['hashes']['gold'] and len(rows)==len(gold)==len(split['ids']) and {r['id'] for r in rows}==set(gold)==set(split['ids'])
    older=set()
    for root in (RC6,RC5,RC4,RC3):older.update(r['id'] for r in readzip(root/'logs/rankings.gz'))
    for path in read(RC4/'logs/local-split.json')['old_sources']:
        o=read(Path(path));f=next(k for k in ('samples','sample','sample_ids') if k in o)
        older.update(k for group in o[f].values() for k in group)
    for path in ('external-split.json','external-v2/external-split.json'):
        older.update(read(RC4/'logs'/path)['ids'])
    assert not older&set(gold)
    life=[q for st in ('dev','test') for lang in ('zh','en') for q in read(SEAL/f'{st}_{lang}.queries.json')]
    pairs={q['pair_id'] for q in life if q['id'] in older}
    assert not pairs&{q['pair_id'] for q in life if q['id'] in gold}
    zhkeys={**read(SEAL/'dev_zh.gold.json'),**read(SEAL/'test_zh.gold.json')}
    known={d for q in life if q['pair_id'] in pairs and q['id'] in zhkeys for d in zhkeys[q['id']]}
    _,qmap,detail=src.locomo()
    def turns(ids):return {(qmap[k]['group'],x[0]) for k in ids if k in qmap for x in detail[k]['turns']}
    assert not turns(gold)&turns(older)
    def world(r):return r['group'].rsplit('|',1)[0]
    worlds={world(r) for root in (RC5,RC6) for r in readzip(root/'logs/rankings.gz') if r['source']=='timl'}
    assert not worlds&{world(r) for r in rows if r['source']=='timl'}
    assert all(len(r['scope_sha'])==64 and (r['kind']!='undated' or (len(r['pool_sha'])==64 and r['pool16']['pairs']==r['token']['trace']['probe_count']==16)) for r in rows)
    assert all(0<len(set(r[a]['ids']))==len(r[a]['ids'])<=10 for r in rows for a in ('token','rc6','pool16') if a in r)
    diffs={};tails={};gates={}
    def compare(key,sub,worldmode=False):
        groups=sorted({world(r) if worldmode else r['group'] for r in sub})
        ix=[np.array([i for i,r in enumerate(sub) if (world(r) if worldmode else r['group'])==g]) for g in groups]
        sels=np.random.default_rng(261126).integers(0,len(groups),(5000,len(groups)))
        draws=[np.concatenate([ix[j] for j in row]) for row in sels]
        qual={};record={}
        for arm in ('token','rc6','pool16'):
            if not all(arm in r for r in sub):continue
            qual[arm]=np.array([metric(r[arm]['ids'],gold[r['id']]) for r in sub])
            ms=np.array([r[arm]['ms'] for r in sub]);assert np.all(ms>0)
            if not worldmode:
                v=result[key]['arms'][arm];assert np.allclose(qual[arm].mean(axis=0),[v['ndcg'],v['recall']]) and abs(np.quantile(ms,.95)-v['p95'])<1e-7
            if arm=='token' and key in ('life_undated','life_all'):
                t={field:float(np.quantile([r[arm][field] for r in sub],.95)) for field in ('ms','repeat_ms','third_ms')}
                t['ci']=np.quantile([np.quantile(ms[d],.95) for d in draws],[.025,.975]).tolist()
                tails[key]=t;gates[key+'_stable_latency']=max(t['ms'],t['repeat_ms'],t['third_ms'],t['ci'][1])<250
        for a in qual.keys()-{'token'}:
            diff=qual['token']-qual[a];ci=np.quantile([diff[d].mean(axis=0) for d in draws],[.025,.975],axis=0)
            delta=diff.mean(axis=0)
            if not worldmode:
                logged=result[key]['delta'][a]
                assert np.allclose(ci[:,0],logged['ndcg_ci']) and np.allclose(ci[:,1],logged['recall_ci'])
            gained=sum(len((set(r['token']['ids'])-set(r[a]['ids']))&set(gold[r['id']])) for r in sub)
            lost=sum(len((set(r[a]['ids'])-set(r['token']['ids']))&set(gold[r['id']])) for r in sub)
            drops=sum(r['token']['ids'].index(d)>r[a]['ids'].index(d) for r in sub for d in set(gold[r['id']])&set(r[a]['ids'])&set(r['token']['ids']))
            record[a]={'delta':delta.tolist(),'ndcg_ci':ci[:,0].tolist(),'recall_ci':ci[:,1].tolist(),'gained':gained,'lost':lost,'shared_evidence_down':drops,'win_tie_loss':[int((diff[:,0]>1e-12).sum()),int((abs(diff[:,0])<=1e-12).sum()),int((diff[:,0]<-1e-12).sum())]}
            if a=='pool16' and (worldmode or key.endswith('_undated')):
                gates[key+'_ndcg']=ci[0,0]>0;gates[key+'_recall']=delta[1]>=-1e-12 and ci[0,1]>=-.01
        diffs[key]=record
    for key in result:
        source,kind=key.split('_');compare(key,[r for r in rows if r['source']==source and (kind=='all' or kind==r['kind'])])
    compare('timl_world',[r for r in rows if r['source']=='timl'],True)
    guards=read(LOG/'guards.json');historical=readzip(LOG/'longmem-replay.gz')
    gates['old_eight']=sum(v['rank']<=10 for v in guards if v['kind']=='life')==8
    gates['old_four']=sum(v['rank']<=10 for v in guards if v['kind']=='locomo')==4
    gates['old_longmem']=len(historical)==120 and all(r['equal'] for r in historical)
    gates['new_longmem']=diffs['longmem_undated']['pool16']['delta'][1]>0 and diffs['longmem_undated']['rc6']['delta'][1]>=-1e-12
    gates['dates']=all(r['token']['ids']==r['rc6']['ids'] for r in rows if r['kind']=='dated')
    prev=readzip(RC6/'logs/rankings.gz');prev_gold=readzip(RC6/'logs/gold.gz')
    gaps={(r['id'],e) for r in prev if r['source'] in ('locomo','life') and 'pool16' in r
           for e in set(prev_gold[r['id']])&set(r['pool16']['ids'])&set(r['token']['ids']) if r['token']['ids'].index(e)>r['pool16']['ids'].index(e)}
    assert gaps=={(r['id'],r['evidence']) for r in readzip(LOG/'review-with-views.gz')}=={(r['id'],r['evidence']) for r in read(LOG/'rank-gap-replay.json')}
    distinct=[r for r in rows if r['source']=='life' and r['kind']=='undated' and not set(gold[r['id']])&known]
    novel={a:np.mean([metric(r[a]['ids'],gold[r['id']]) for r in distinct],axis=0).tolist() for a in ('token','rc6','pool16')} if distinct else {}
    save(LOG/'audit.json',{'count':len(rows),'undated_pools':sum(r['kind']=='undated' for r in rows),'bootstrap':5000,'comparisons':diffs,'tail':tails,
            'old_rank_gaps':len(gaps),'novel_life_n':len(distinct),'novel_life':novel,'gates':{k:bool(v) for k,v in gates.items()},'promote':bool(all(gates.values()))})
    print('audit verified',len(rows),'promote',all(gates.values()),flush=True)
if __name__=='__main__':main()

