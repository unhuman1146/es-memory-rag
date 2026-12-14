"""Replay the old LongMemEval panel and both named misses before unsealing any new results."""
from collections import Counter
from datetime import datetime
import gc,random,time
import numpy as np,torch
from env5 import *
from shared_eval import make_index,local_models,quality
import moyuan_attributed_memory as mod
def main():
    # Stress the optimized passage selector against the prior scalar implementation, including exact ties.
    rng=random.Random(510);m=0
    for n in (350,384,1000,3400):
        for width in (24,64,137,212):
            for mode in ('repeat','random','empty'):
                keys=list(range(28));ids=[rng.choice(keys) for _ in range(n)] if mode!='repeat' else (keys*((n+27)//28))[:n]
                q=[] if mode=='empty' else rng.choices(keys,k=12);weights={i:float(rng.choice([.2,.7,1.])) for i in q};pairs=set(zip(q,q[1:]))
                assert mod.fast_focused(ids,width,weights,pairs,[91])==mod.focused(ids,width,weights,pairs,[91]);m+=1
    old=readzip(RC4/'logs/rankings.gz');keys=readzip(RC4/'logs/audited-gold.gz')
    expected={r['id']:r for r in old if r['source']=='longmem'}
    full=src.fetch(src.LME_URL,src.LME_HASH,203747989)
    samples=[v for v in full if 'lme-'+v['question_id'] in expected];del full;assert len(samples)==48;gc.collect()
    until=time.monotonic()+1200
    while not (LOG/'frozen.json').exists():
        if time.monotonic()>until:raise TimeoutError('development did not complete')
        time.sleep(2)
    fp=read(LOG/'frozen.json')
    policy=dict(fp['policy'],crowded=17)
    # A 16-candidate pool never needs a second pass under this recall-first variant.
    olddev=readzip(LOG/'named-development.gz')
    def avg(field):return np.mean([quality(r[field][:10],r['gold']) for r in olddev],axis=0).tolist()
    dev_quality={'single':avg('attr'),'fixed':avg('fixed'),'initial':np.mean([r['options'][str((fp['policy']['crowded'],fp['policy']['positive'],fp['policy']['attribution']))][0] for r in olddev],axis=0).tolist()}
    model=local_models();ds,qs,_=src.locomo();replay=[]
    for r in read(RC4/'logs/replay-final.json'):
        pass
    for r in read(RC4/'logs/replay-final.json')['rows']:
        q=qs[r['id']];ix=make_index(ds[q['group']],model);allowed=permit(q,ix.documents)
        order,tr=mod.ranked(ix,q['query'],allowed,policy)
        ids=[ix.documents[i]['id'] for i in order]
        assert [d['id'] for d in mod.search(ix,q['query'],allowed=allowed,policy=policy)]==ids[:10]
        replay.append({**r,'rc5':ids.index(r['evidence'])+1,'trace':tr});ix.close()
    assert all(r['rc5']<=10 for r in replay)
    save(LOG/'final-replay.json',replay);print('final named replay',[r['rc5'] for r in replay],flush=True)
    rows=[]
    for v in samples:
        g='lme-'+v['question_id'];doc=[];seen=set()
        def minute(x):return datetime.strptime(x[:10]+' '+x[-5:],'%Y/%m/%d %H:%M')
        for sid,sess,date in zip(v['haystack_session_ids'],v['haystack_sessions'],v['haystack_dates'],strict=True):
            if minute(date)>minute(v['question_date']):continue
            assert sid not in seen;seen.add(sid)
            key=digest('rc4-session:'+g+':'+sid)[:32]
            txt=date+'\n'+'\n'.join(t['role']+'：'+t['content'] for t in sess if isinstance(t.get('content'),str) and t['content'].strip())
            doc.append({'id':key,'text':txt,'metadata':{'owner':g,'session':key,'thread':g,'speaker':'user/assistant','turn':len(doc),'chronological':True}})
        ix=make_index(doc,model);mod.cache_documents(ix)
        torch.cuda.synchronize();t=time.perf_counter();got=mod.search(ix,v['question'],allowed=list(range(len(doc))),policy=policy);torch.cuda.synchronize()
        ids=[d['id'] for d in got];rows.append({'id':g,'ids':ids,'old_equal':ids==expected[g]['token']['ids'],'ms':(time.perf_counter()-t)*1000,
                          'rc5':quality(ids,keys[g]),'rc4':quality(expected[g]['token']['ids'],keys[g]),'fixed':quality(expected[g]['pool16']['ids'],keys[g]),'kind':ix.last_trace['kind']})
        ix.close();gc.collect()
        if len(rows)%12==0:print('old LongMemEval',len(rows),flush=True)
    save(LOG/'longmem-replay.gz',rows)
    summary={a:np.mean([r[a] for r in rows],axis=0).tolist() for a in ('rc5','rc4','fixed')}
    save(LOG/'locked.json',{'utc':time.time(),'policy':policy,'initial_freeze':sha(LOG/'frozen.json'),'old_lme':summary,'identical_old_lme':sum(r['old_equal'] for r in rows),'old_lme_p95':np.quantile([r['ms'] for r in rows],.95),'named_calibration':dev_quality,
            'selector_equivalence_cases':m,'module':sha(ROOT/'product/moyuan_attributed_memory.py'),'code_review':sha(Path(__file__))})
    print('locked',summary,flush=True)
if __name__=='__main__':main()
