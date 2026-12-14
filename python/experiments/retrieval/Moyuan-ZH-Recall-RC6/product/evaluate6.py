"""Produce blinded predictions and commit them before accepting a key. All methods use the same pool."""
import collections,gc,itertools,statistics,time
import numpy as np,torch
from env6 import *
from shared_eval import local_models,make_index,quality
import moyuan_budget_router as baseline
import moyuan_attributed_memory as former
import moyuan_record_memory as current
old_eval=load_file('rc3_bootstrap',RC3/'product/experiment.py')
P5=read(RC5/'logs/locked.json')['policy'];P2={**read(RC2/'logs/frozen.json')['policy'],'easy':2,'medium':2}
def predict(test,corpus):
    plan=read(LOG/'ready.json');split=read(LOG/'split.json');freeze=read(LOG/'locked.json')
    assert plan['split']==sha(LOG/'split.json') and plan['freeze']==sha(LOG/'locked.json') and all(sha(ROOT/'product'/k)==v for k,v in plan['code'].items())
    assert freeze['module']==sha(ROOT/'product/moyuan_record_memory.py')
    assert fingerprint(test)==split['hashes']['queries'] and all(fingerprint(d)==split['hashes']['corpus'][g] for g,d in corpus.items())
    model=local_models();policy=freeze['policy'];shape=[];last_pool=[];timings=[]
    def wrap(ix,q,scope):
        start=time.perf_counter();out=original(ix,q,scope);timings.append((time.perf_counter()-start)*1000);last_pool.append(out[2]);return out
    original=baseline.retrieve;assert original is current.retrieve and original is former.retrieve
    baseline.retrieve=current.retrieve=former.retrieve=wrap
    handle=model[1]._model.model.register_forward_pre_hook(lambda m,a,kw:shape.append(tuple(kw['input_ids'].shape)),with_kwargs=True)
    rows=[];build=[]
    try:
        for g,qlist in itertools.groupby(sorted(test,key=lambda q:q['group']),lambda q:q['group']):
            cache=TMP/('pred-'+digest(g)[:24]+'.gz')
            if cache.exists():
                done=readzip(cache);rows.extend(done['rows']);build.append(done['build']);continue
            ix=make_index(corpus[g],model)
            for i in range(len(ix.documents)):ix.rerank_text(i,'')
            t=time.perf_counter();former.cache_documents(ix)
            profile={'group':g,'document_token_cache_ms':(time.perf_counter()-t)*1000,'cached_docs':len(ix._attributed_token_table),
                     'bytes':sum(a.nbytes for a in ix._attributed_token_table.values())}
            group=[]
            for q in qlist:
                scope=permit(q,ix.documents);valid={ix.documents[i]['id'] for i in scope}
                arms={'token':lambda:current.search(ix,q['query'],allowed=scope,policy=policy),'rc5':lambda:former.search(ix,q['query'],allowed=scope,policy=P5)}
                if q['kind']=='undated':arms['pool16']=lambda:baseline.search(ix,q['query'],allowed=scope,policy=P2)
                row={k:q[k] for k in ('id','group','kind','source')};row['visible']=len(scope);row['scope_sha']=fingerprint(sorted(valid))
                repeat=int(digest('repeat6'+q['id'])[:8],16)%4==0
                for rep in range(1+int(repeat)):
                    for arm in sorted(arms,key=lambda name:digest('order6'+q['id']+str(rep)+name)):
                        shape.clear();last_pool.clear();timings.clear();n=model[1].pairs_scored
                        torch.cuda.synchronize();t=time.perf_counter();got=arms[arm]();torch.cuda.synchronize();ms=(time.perf_counter()-t)*1000
                        ids=[d['id'] for d in got];physical=sum(b*l for b,l in shape)
                        assert len(ids)==len(set(ids))<=10 and set(ids)<=valid
                        if q['kind']=='undated':
                            assert len(last_pool)==1 and len(last_pool[0])==16
                            sig=fingerprint([ix.documents[i]['id'] for i in last_pool[0]])
                            assert row.setdefault('pool_sha',sig)==sig
                        if rep:
                            assert row[arm]['ids']==ids and row[arm]['tokens']==physical
                            row[arm]['repeat_ms']=ms
                        else:
                            row[arm]={'ids':ids,'ms':ms,'tokens':physical,'pairs':model[1].pairs_scored-n,'retrieve_ms':sum(timings)}
                            if arm=='token' and q['kind']=='undated':
                                row[arm]['trace']=dict(ix.last_trace)
                                assert physical==ix.last_trace['physical_tokens']
                                if ix.last_trace['kind']=='dated_records':assert physical<=ix.last_trace['budget']
                group.append(row)
            save(cache,{'rows':group,'build':profile});rows.extend(group);build.append(profile);ix.close();gc.collect()
            if not g.startswith(('lme-','timl-')) or len(rows)%8<2:print('ranked',len(rows),g,flush=True)
    finally:
        handle.remove();baseline.retrieve=former.retrieve=current.retrieve=original
    assert len(rows)==len(test)==len({r['id'] for r in rows})
    save(LOG/'index-costs.gz',build);save(LOG/'rankings.gz',rows)
    save(LOG/'committed.json',{'utc':time.time(),'sha':sha(LOG/'rankings.gz'),'freeze':sha(LOG/'locked.json'),'ready':sha(LOG/'ready.json')})
    return rows

def grade(rows,gold):
    assert set(gold)=={r['id'] for r in rows} and fingerprint(gold)==read(LOG/'split.json')['hashes']['gold']
    result={}
    for src in ('locomo','life','longmem','timl'):
        for kind in (('undated','dated','all') if src=='life' else ('undated',)):
            sub=[r for r in rows if r['source']==src and (kind=='all' or r['kind']==kind)]
            if not sub:continue
            v={};arms=[a for a in ('token','pool16','rc5') if all(a in r for r in sub)]
            v['arms']={a:old_eval.measure(sub,gold,a) for a in arms}
            v['delta']={a:old_eval.paired(sub,gold,a) for a in arms if a!='token'}
            v['visible']=[min(r['visible'] for r in sub),max(r['visible'] for r in sub)]
            v['identical_previous']=sum(r['token']['ids']==r['rc5']['ids'] for r in sub)
            for a in arms:
                reps=[r[a]['repeat_ms'] for r in sub if 'repeat_ms' in r[a]]
                v['arms'][a]['repeat_n']=len(reps)
                v['arms'][a]['repeat_p95']=float(np.quantile(reps,.95)) if reps else None
            result[src+'_'+kind]=v
    save(LOG/'results.json',result);print('graded',len(rows),flush=True)

def reader_inputs(test,corpus,answers,gold,rows):
    import re
    qs={q['id']:q for q in test};groups=set();out=[]
    for r in sorted((r for r in rows if r['source']=='locomo'),key=lambda r:digest('reader6'+r['id'])):
        q=qs[r['id']];g=q['group']
        if g in groups:continue
        docs={d['id']:d['text'] for d in corpus[g]};arms=collections.defaultdict(list)
        for arm in ('token','pool16'):arms[tuple(r[arm]['ids'])].append(arm)
        if re.search(r'密码|验证码|银行卡|病历|身份证|社保|住址|访问码|password|credential',q['query']+''.join(docs[k] for ids in arms for k in ids),re.I):continue
        if len(groups)<2:arms[()]=['empty']
        for ids,names in arms.items():out.append({'id':r['id'],'query':q['query'],'document_ids':list(ids),'text':[docs[i][:620] for i in ids],'arms':names,'references':[answers[r['id']]],'gold':gold[r['id']]})
        groups.add(g)
        if len(groups)==6:break
    assert len(groups)>=3;save(LOG/'reader-inputs.json.gz',out)
