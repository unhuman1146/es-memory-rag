"""Replay all previous LongMemEval tests and named evidence through the integrated search path."""
from env7 import *
from datetime import datetime
import gc,numpy as np
def main():
    historical={}
    for root,arm in ((RC5,'token'),(RC6,'token')):
        gold=readzip(root/'logs/gold.gz')
        for r in readzip(root/'logs/rankings.gz'):
            if r['source']=='longmem':
                historical[r['id']]=(r[arm]['ids'],r['pool16']['ids'],gold[r['id']])
    raw=src.fetch(src.LME_URL,src.LME_HASH,203747989);samples=[v for v in raw if 'lme-'+v['question_id'] in historical];del raw;gc.collect()
    ds,qs,_=src.locomo();ds.update(read(SEAL/'corpora.json'));qs.update({q['id']:q for q in read(SEAL/'test_zh.queries.json')})
    while not (LOG/'selected.json').exists():time.sleep(2)
    import moyuan_order_memory as module
    from shared_eval import make_index,local_models,quality
    fit=read(LOG/'selected.json');policy=fit['policy'];assert sha(ROOT/'product/moyuan_order_memory.py')==fit['module']
    model=local_models();sent=read(RC6/'logs/named-replay.json')+read(RC6/'logs/life-replay.json')
    replay=[];gaps=read(LOG/'rank-gaps.json');reviewed=[]
    keys={x['id'] for x in sent+gaps}
    for g in sorted({qs[k]['group'] for k in keys}):
        ix=make_index(ds[g],model);module.previous.previous.cache_documents(ix)
        for k in sorted(k for k in keys if qs[k]['group']==g):
            q=qs[k];got=[v['id'] for v in module.search(ix,q['query'],allowed=permit(q,ix.documents),policy=policy)]
            for item in (v for v in sent if v['id']==k):
                e=item['evidence'];replay.append({'id':k,'evidence':e,'old':item['rc6'],'rank':got.index(e)+1 if e in got else 999,'kind':'life' if k.startswith('lifebench-') else 'locomo'})
            for item in (v for v in gaps if v['id']==k):
                e=item['evidence'];reviewed.append({**item,'rc7_rank':got.index(e)+1 if e in got else None})
        ix.close();gc.collect()
    assert len(reviewed)==len(gaps)
    save(LOG/'rank-gap-replay.json',reviewed)
    save(LOG/'guards.json',replay)
    print('old evidence',[(v['old'],v['rank']) for v in replay],flush=True)
    def minute(date):return datetime.strptime(date[:10]+' '+date[-5:],'%Y/%m/%d %H:%M')
    results=[]
    for v in samples:
        g='lme-'+v['question_id'];docs=[]
        for sid,sess,date in zip(v['haystack_session_ids'],v['haystack_sessions'],v['haystack_dates'],strict=True):
            if minute(date)>minute(v['question_date']):continue
            body='\n'.join(t['role']+'：'+t['content'] for t in sess if isinstance(t.get('content'),str) and t['content'].strip())
            if not body:continue
            k=digest(g+'@'+sid)[:32];docs.append({'id':k,'text':date+'\n'+body,'metadata':{'owner':g,'session':k,'thread':g,'speaker':'user/assistant','turn':len(docs),'chronological':True}})
        ix=make_index(docs,model);module.previous.previous.cache_documents(ix)
        got=[d['id'] for d in module.search(ix,v['question'],allowed=list(range(len(docs))),policy=policy)]
        old,fixed,gold=historical[g]
        results.append({'id':g,'ids':got,'equal':got==old,'rc7':quality(got,gold),'previous':quality(old,gold),'fixed':quality(fixed,gold)})
        ix.close();gc.collect()
        if len(results)%20==0:print('old LME',len(results),flush=True)
    assert len(results)==len(historical)==120
    save(LOG/'longmem-replay.gz',results)
    summary={'count':len(results),'identical':sum(r['equal'] for r in results),'means':{k:np.mean([r[k] for r in results],axis=0).tolist() for k in ('rc7','previous','fixed')}}
    save(LOG/'regression.json',summary);print('regression',summary,flush=True)
    files=['moyuan_order_memory.py','env7.py','review.py','fit7.py','holdout7.py','evaluate7.py','regress7.py','refine7.py','adaptive_fit7.py']
    save(LOG/'ready.json',{'utc':time.time(),'code':{k:sha(ROOT/'product'/k) for k in files},'fit':sha(LOG/'selected.json'),'protocol':sha(LOG/'protocol.json'),'split':sha(LOG/'split.json'),'replay':sha(LOG/'regression.json')})
if __name__=='__main__':main()

