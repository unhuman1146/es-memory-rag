"""Measure genuine per-query searches, then commit every prediction before grading."""
import gc,itertools,time
import numpy as np,torch
from env7 import *
from shared_eval import local_models,make_index
import moyuan_budget_router as baseline
import moyuan_record_memory as prior
import moyuan_order_memory as current
old_eval=load_file('rc3_bootstrap',RC3/'product/experiment.py')
P6=read(RC6/'logs/locked.json')['policy']
P2={**read(RC2/'logs/frozen.json')['policy'],'easy':2,'medium':2}
def predict(test,corpus):
    ready=read(LOG/'ready.json');split=read(LOG/'split.json')
    assert ready['split']==sha(LOG/'split.json') and ready['protocol']==sha(LOG/'protocol.json') and ready['fit']==sha(LOG/'selected.json')
    assert all(sha(ROOT/'product'/k)==v for k,v in ready['code'].items())
    assert split['hashes']['queries']==fingerprint(test) and all(fingerprint(d)==split['hashes']['corpus'][g] for g,d in corpus.items())
    model=local_models();policy=read(LOG/'selected.json')['policy']
    original=baseline.retrieve;assert original is prior.retrieve and original is current.retrieve
    traces=[];shape=[]
    def wrapper(ix,q,scope):
        out=original(ix,q,scope);traces.append(out[2]);return out
    current.retrieve=baseline.retrieve=prior.retrieve=wrapper
    hook=model[1]._model.model.register_forward_pre_hook(lambda m,a,kw:shape.append(tuple(kw['input_ids'].shape)),with_kwargs=True)
    rows=[]
    try:
        for g,qs in itertools.groupby(sorted(test,key=lambda q:q['group']),key=lambda q:q['group']):
            group=list(qs);cache=TMP/('new-'+ready['fit'][:12]+digest(g)[:20]+'.gz')
            if cache.exists():rows.extend(readzip(cache));continue
            ix=make_index(corpus[g],model)
            for i in range(len(ix.documents)):ix.rerank_text(i,'')
            prior.previous.cache_documents(ix)
            cases={q['id']:{**{k:q[k] for k in ('id','group','source','kind')}} for q in group}
            for rep in range(3 if group[0]['source']=='life' else 2):
                for q in sorted(group,key=lambda q:digest('pass7'+str(rep)+q['id'])):
                    if rep and q['source']!='life' and int(digest('repeat7'+q['id'])[:8],16)%4:continue
                    k=q['id'];r=cases[k];scope=permit(q,ix.documents);valid={ix.documents[i]['id'] for i in scope}
                    r['visible']=len(scope);r['scope_sha']=fingerprint(sorted(valid))
                    arms={'token':lambda:current.search(ix,q['query'],allowed=scope,policy=policy),
                          'rc6':lambda:prior.search(ix,q['query'],allowed=scope,policy=P6)}
                    if q['kind']=='undated':arms['pool16']=lambda:baseline.search(ix,q['query'],allowed=scope,policy=P2)
                    for a in sorted(arms,key=lambda a:digest('arm7'+k+str(rep)+a)):
                        shape.clear();traces.clear();startpairs=model[1].pairs_scored
                        torch.cuda.synchronize();t=time.perf_counter();got=arms[a]();torch.cuda.synchronize()
                        ms=(time.perf_counter()-t)*1000
                        ids=[x['id'] for x in got];assert len(ids)==len(set(ids))<=10 and set(ids)<=valid
                        tokens=sum(n*l for n,l in shape)
                        if q['kind']=='undated':
                            assert len(traces)==1 and len(traces[0])==16
                            sig=fingerprint([ix.documents[i]['id'] for i in traces[0]])
                            assert r.setdefault('pool_sha',sig)==sig
                        if rep:
                            assert r[a]['ids']==ids and r[a]['tokens']==tokens
                            r[a]['repeat_ms' if rep==1 else 'third_ms']=ms
                        else:
                            r[a]={'ids':ids,'ms':ms,'pairs':model[1].pairs_scored-startpairs,'tokens':tokens}
                            if a=='token' and q['kind']=='undated':
                                r[a]['trace']=dict(ix.last_trace)
                                assert ix.last_trace['physical_tokens']==tokens
            group_rows=list(cases.values());save(cache,group_rows);rows.extend(group_rows);ix.close();gc.collect()
            if not g.startswith(('lme-','timl-')) or len(rows)%8<2:print('ranked',len(rows),g,flush=True)
    finally:
        hook.remove();current.retrieve=baseline.retrieve=prior.retrieve=original
    assert len(rows)==len(test)==len({r['id'] for r in rows})
    save(LOG/'rankings.gz',rows)
    save(LOG/'committed.json',{'utc':time.time(),'sha':sha(LOG/'rankings.gz'),'ready':sha(LOG/'ready.json')})
    return rows

def grade(rows,gold):
    assert set(gold)=={r['id'] for r in rows} and fingerprint(gold)==read(LOG/'split.json')['hashes']['gold']
    result={}
    for src in ('locomo','life','longmem','timl'):
        for kind in (('undated','dated','all') if src=='life' else ('undated',)):
            sub=[r for r in rows if r['source']==src and (kind=='all' or r['kind']==kind)]
            if not sub:continue
            v={};arms=[a for a in ('token','pool16','rc6') if all(a in r for r in sub)]
            v['arms']={a:old_eval.measure(sub,gold,a) for a in arms}
            v['delta']={a:old_eval.paired(sub,gold,a) for a in arms if a!='token'}
            v['visible']=[min(r['visible'] for r in sub),max(r['visible'] for r in sub)]
            v['identical_previous']=sum(r['token']['ids']==r['rc6']['ids'] for r in sub)
            for a in arms:
                reps=[r[a]['repeat_ms'] for r in sub if 'repeat_ms' in r[a]]
                v['arms'][a]['repeat_n']=len(reps)
                v['arms'][a]['repeat_p95']=float(np.quantile(reps,.95)) if reps else None
            result[src+'_'+kind]=v
    save(LOG/'results.json',result);print('graded',len(rows),flush=True)

def reader_inputs(test,corpus,answers,gold,rows):
    import collections,re
    qs={q['id']:q for q in test};groups=set();out=[]
    for r in sorted((r for r in rows if r['source']=='locomo'),key=lambda r:digest('reader7'+r['id'])):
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
