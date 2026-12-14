"""Verify the chosen route on original historical indexes, before unblinding the new questions."""
import gc,collections
from datetime import datetime
from env6 import *
from shared_eval import make_index,local_models,quality
import numpy as np
def main():
    old=readzip(RC5/'logs/rankings.gz');old_gold=readzip(RC5/'logs/gold.gz')
    expected={r['id']:r for r in old if r['source']=='longmem'}
    full=src.fetch(src.LME_URL,src.LME_HASH,203747989)
    samples=[v for v in full if 'lme-'+v['question_id'] in expected];del full;gc.collect();assert len(samples)==64
    while not (LOG/'fitted.json').exists():time.sleep(2)
    fitted=read(LOG/'fitted.json');policy=fitted['policy']
    module_path=ROOT/'product/moyuan_record_memory.py'
    bridge=read(LOG/'host-projection.json')
    assert sha(module_path)==bridge['runtime'] and fitted['module']==bridge['development_runtime'] and bridge['fit']==sha(LOG/'fitted.json')
    mod=load_file('rc6_fitted_runtime',module_path);model=local_models()
    previous=read(RC5/'logs/final-replay.json');ds,qs,_=src.locomo();named=[]
    for r in previous:
        q=qs[r['id']];ix=make_index(ds[q['group']],model)
        scope=permit(q,ix.documents);ids=[ix.documents[i]['id'] for i in mod.ranked(ix,q['query'],scope,policy)[0]]
        assert [d['id'] for d in mod.search(ix,q['query'],allowed=scope,policy=policy)]==ids[:10]
        named.append({**r,'rc6':ids.index(r['evidence'])+1});ix.close()
    assert all(r['rc6']==r['rc5']<=10 for r in named)
    save(LOG/'named-replay.json',named)
    diag=read(LOG/'diagnosis.json');cases={r['id']:r for r in readzip(TMP/'old-candidates.gz')}
    qs={q['id']:q for q in read(SEAL/'test_zh.queries.json')};data=read(SEAL/'corpora.json');out=[]
    for g in sorted({r['group'] for r in diag}):
        ix=make_index(data[g],model)
        for r in [r for r in diag if r['group']==g]:
            q=qs[r['id']];scope=permit(q,ix.documents);k=r['evidence'];text,base,probes,cf=mod.retrieve(ix,q['query'],scope)
            assert [ix.documents[i]['id'] for i in probes]==cases[q['id']]['probes']
            ids=[ix.documents[i]['id'] for i in mod.ranked(ix,q['query'],scope,policy)[0]]
            visible=mod.search(ix,q['query'],allowed=scope,policy=policy);assert ids[:10]==[d['id'] for d in visible]
            out.append({'id':q['id'],'evidence':k,'rc6':ids.index(k)+1,'trace':dict(ix.last_trace)})
        ix.close();gc.collect();print('old LifeBench',g,len(out),flush=True)
    save(LOG/'life-replay.json',out)
    rows=[]
    for v in samples:
        g='lme-'+v['question_id'];docs=[];seen=set()
        def minute(x):return datetime.strptime(x[:10]+' '+x[-5:],'%Y/%m/%d %H:%M')
        for sid,sess,date in zip(v['haystack_session_ids'],v['haystack_sessions'],v['haystack_dates'],strict=True):
            if minute(date)>minute(v['question_date']):continue
            assert sid not in seen;seen.add(sid);body='\n'.join(t['role']+'：'+t['content'] for t in sess if isinstance(t.get('content'),str) and t['content'].strip())
            if not body:continue
            k=digest(g+'@'+sid)[:32];docs.append({'id':k,'text':date+'\n'+body,'metadata':{'owner':g,'session':k,'thread':g,'speaker':'user/assistant','turn':len(docs),'chronological':True}})
        ix=make_index(docs,model);mod.previous.cache_documents(ix)
        got=[d['id'] for d in mod.search(ix,v['question'],allowed=list(range(len(docs))),policy=policy)]
        rows.append({'id':g,'ids':got,'old_equal':got==expected[g]['token']['ids'],'rc6':quality(got,old_gold[g]),'rc5':quality(expected[g]['token']['ids'],old_gold[g]),'fixed':quality(expected[g]['pool16']['ids'],old_gold[g])})
        ix.close();gc.collect()
        if len(rows)%16==0:print('old LongMemEval',len(rows),flush=True)
    save(LOG/'longmem-replay.gz',rows);s={k:np.mean([r[k] for r in rows],axis=0).tolist() for k in ('rc6','rc5','fixed')}
    save(LOG/'locked.json',{'utc':time.time(),'policy':policy,'module':sha(ROOT/'product/moyuan_record_memory.py'),'fit':sha(LOG/'fitted.json'),
                'identical_old_lme':sum(r['old_equal'] for r in rows),'old_lme':s,'old_life':sum(r['rc6']<=10 for r in out),'old_named':[r['rc6'] for r in named]})
    print('locked',s,flush=True)
if __name__=='__main__':main()
