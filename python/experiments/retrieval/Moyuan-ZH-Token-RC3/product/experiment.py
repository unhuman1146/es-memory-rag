"""Calibrate budgets on development people; open blind judgments only after saving ranks."""
import collections
import gc
import itertools
import math
import statistics
import time
from holdout import LOG,ROOT,TMP,RC2,SEAL,read,readzip,save,sha,digest
from shared_eval import local_models,make_index,quality
from moyuan_budget_router import retrieve,rerank,search as previous
from moyuan_token_memory import search,score_budget
import numpy as np
import torch

PROFILES=[{'easy_tokens':1536,'hard_tokens':2048,'width':96,'minimum':24},
          {'easy_tokens':1920,'hard_tokens':2560,'width':144,'minimum':32},
          {'easy_tokens':2304,'hard_tokens':3328,'width':224,'minimum':48}]
WEIGHTS=(.60,.85,1.)
def permit(q,docs):
    return [i for i,d in enumerate(docs) if d['metadata'].get('owner',q['group'])==q['group'] and d['metadata']['turn']<q['cutoff']]

def index_for(docs,models):
    ix=make_index(docs,models)
    for i in range(len(docs)):ix.rerank_text(i,'')
    return ix

def development(items,corpus,models):
    gold=readzip(TMP/'dev-gold.gz');old=read(RC2/'logs/frozen.json')['policy']
    sample=[]
    for g,questions in itertools.groupby(sorted(items,key=lambda q:q['group']),lambda q:q['group']):
        ix=index_for(corpus[g],models)
        for q in questions:
            wanted=gold[q['id']];allowed=permit(q,ix.documents)
            text,base,probes,conf=retrieve(ix,q['query'],allowed)
            ref=previous(ix,q['query'],allowed=allowed,policy={**old,'easy':2,'medium':2})
            host=ix.search(q['query'],allowed=allowed,limit=10,route='probe16')
            row={'id':q['id'],'group':g,'control':[quality([d['id'] for d in x],wanted) for x in (host,ref)],'options':{}}
            for i in sorted(range(len(PROFILES)),key=lambda i:digest(q['id']+str(i))):
                p=PROFILES[i];scores,trace=score_budget(ix.reranker,text,[ix.documents[i]['text'] for i in probes],conf,p)
                for w in WEIGHTS:
                    order=rerank(base,probes[:len(scores)],scores,w)
                    nd,rc=quality([ix.documents[j]['id'] for j in order[:10]],wanted)
                    row['options'][f'{i}/{w}']=[nd,rc,trace['padded_tokens']]
            sample.append(row)
        ix.close();gc.collect();print('developed',g,len(sample),flush=True)
    def select(data):
        reference=max(statistics.mean(x['control'][i][1] for x in data) for i in (0,1))
        opts={}
        for key in data[0]['options']:
            a=np.asarray([r['options'][key] for r in data]);nd,rc,tok=map(float,a.mean(axis=0))
            opts[key]={'ndcg':nd,'recall':rc,'tokens':tok,'utility':nd+.30*rc-.000012*tok}
        # Prefer non-regressing development recall. When none qualifies, allow at most .005 below the best feasible recall.
        floor=min(reference,max(v['recall'] for v in opts.values()))-.005
        eligible=[k for k,v in opts.items() if v['recall']>=floor]
        return max(eligible,key=lambda k:opts[k]['utility']),opts
    key,stats=select(sample);i,w=key.split('/')
    save(LOG/'development.gz',sample)
    return {'utc':time.time(),'policy':{**PROFILES[int(i)],'weight':float(w)},'choice':key,'options':stats,
        'leave_person_out_choices':{g:select([r for r in sample if r['group']!=g])[0] for g in sorted({r['group'] for r in sample})},'development_n':len(sample)}

def validate_model(ranker):
    texts=['我周六准备带一张蓝色地图。','红色书签夹在手册中。']
    q='周末准备带什么？'
    native=ranker.score(q,texts)
    score,t=score_budget(ranker,q,texts,.2,{'easy_tokens':4096,'hard_tokens':4096,'minimum':32,'width':256})
    assert t['excerpted']==0 and np.allclose(native,score,atol=.003,rtol=.001)
    return max(abs(a-b) for a,b in zip(native,score))

def collect(items,corpus,models,policy):
    old=read(RC2/'logs/frozen.json')['policy'];out=[]
    shapes=[]
    hook=models[1]._model.register_forward_pre_hook(lambda m,args,kw:shapes.append(tuple(kw['input_ids'].shape)),with_kwargs=True)
    try:
        for group,items_iter in itertools.groupby(sorted(items,key=lambda q:q['group']),lambda q:q['group']):
            qs=list(items_iter);checkpoint=TMP/('test-'+digest(group)[:20]+'.gz')
            if checkpoint.exists():out.extend(readzip(checkpoint));continue
            ix=index_for(corpus[group],models);batch=[]
            for q in qs:
                allowed=permit(q,ix.documents);valid={ix.documents[j]['id'] for j in allowed}
                arms={'token':lambda:search(ix,q['query'],allowed=allowed,policy=policy),
                      'rc2':lambda:previous(ix,q['query'],allowed=allowed,policy=old),
                      'fixed':lambda:ix.search(q['query'],allowed=allowed,limit=10,route='probe16')}
                if q['kind']=='undated':arms['pool16']=lambda:previous(ix,q['query'],allowed=allowed,policy={**old,'easy':2,'medium':2})
                key=q['id'];row={k:q[k] for k in ('id','group','kind','source')};row['visible']=len(valid)
                repeat=int(digest('rc3-repeat-v1'+key)[:8],16)%4==0
                for rep in range(1+int(repeat)):
                    for arm in sorted(arms,key=lambda a:digest(str(rep)+'rc3-paired'+key+a)):
                        before=models[1].pairs_scored;shapes.clear()
                        torch.cuda.synchronize();t=time.perf_counter();found=arms[arm]();torch.cuda.synchronize()
                        elapsed=(time.perf_counter()-t)*1000
                        ids=[d['id'] for d in found];tokens=sum(n*l for n,l in shapes)
                        assert len(ids)==len(set(ids))<=10 and set(ids)<=valid
                        if arm=='token' and q['kind']=='undated':assert tokens==ix.last_trace['padded_tokens']<=ix.last_trace['budget']
                        if rep:
                            assert row[arm]['ids']==ids and row[arm]['tokens']==tokens
                            row[arm]['repeat_ms']=elapsed
                        else:row[arm]={'ids':ids,'ms':elapsed,'tokens':tokens,'pairs':models[1].pairs_scored-before}
                        if not rep and arm=='token' and q['kind']=='undated':row[arm]['trace']=ix.last_trace.copy()
                batch.append(row)
            save(checkpoint,batch);out.extend(batch);ix.close();gc.collect()
            print('sealed ranks',group,len(out),flush=True)
    finally:hook.remove()
    return out

def measure(rows,gold,arm):
    score=[quality(r[arm]['ids'],gold[r['id']]) for r in rows]
    lat=[r[arm]['ms'] for r in rows]
    return {'n':len(rows),'ndcg':float(np.mean([p[0] for p in score])),'recall':float(np.mean([p[1] for p in score])),
        'median':float(np.median(lat)),'p95':float(np.quantile(lat,.95)),'tokens':statistics.mean(r[arm]['tokens'] for r in rows),
        'pairs':statistics.mean(r[arm]['pairs'] for r in rows)}

def paired(rows,gold,arm):
    groups=sorted({r['group'] for r in rows});cluster=[[j for j,r in enumerate(rows) if r['group']==g] for g in groups]
    vals=np.asarray([np.subtract(quality(r['token']['ids'],gold[r['id']]),quality(r[arm]['ids'],gold[r['id']])) for r in rows])
    a=np.array([r['token']['ms'] for r in rows]);b=np.array([r[arm]['ms'] for r in rows])
    rng=np.random.default_rng(261126);samples=rng.integers(0,len(groups),(5000,len(groups)))
    sums=np.array([vals[idx].sum(axis=0) for idx in cluster]);sizes=np.array([len(idx) for idx in cluster])
    boots=sums[samples].sum(axis=1)/sizes[samples].sum(axis=1)[:,None]
    lag=[]
    for draw in samples:
        idx=np.concatenate([cluster[i] for i in draw])
        lag.append(np.quantile(a[idx],.95)-np.quantile(b[idx],.95))
    return {'clusters':len(groups),'ndcg_delta':float(vals[:,0].mean()),'ndcg_ci':np.quantile(boots[:,0],[.025,.975]).tolist(),
            'recall_delta':float(vals[:,1].mean()),'recall_ci':np.quantile(boots[:,1],[.025,.975]).tolist(),'p95_delta':float(np.quantile(a,.95)-np.quantile(b,.95)),
            'p95_ci':np.quantile(lag,[.025,.975]).tolist()}

def grade(rows):
    gold=readzip(TMP/'test-gold.gz');assert {r['id'] for r in rows}==set(gold)
    results={}
    for src in ('life','locomo'):
        for kind in ('undated','dated','all'):
            sub=[r for r in rows if r['source']==src and (r['kind']==kind or kind=='all')]
            if not sub:continue
            arms=[a for a in ('token','fixed','pool16','rc2') if all(a in r for r in sub)]
            result={'arms':{a:measure(sub,gold,a) for a in arms},'delta':{a:paired(sub,gold,a) for a in arms if a!='token'},
                    'scope':[min(r['visible'] for r in sub),max(r['visible'] for r in sub)],'same_previous':sum(r['token']['ids']==r['rc2']['ids'] for r in sub)}
            repeated=[r for r in sub if 'repeat_ms' in r['token']]
            result['repeated']={a:{'n':len(repeated),'p95':float(np.quantile([r[a]['repeat_ms'] for r in repeated],.95))} for a in arms} if repeated else {}
            results[src+'_'+kind]=result
    return results

def main():
    split=read(LOG/'split.json');assert all(sha(TMP/n)==h for n,h in split['inputs'].items())
    manifest=read(RC2/'SHA256SUMS.json');assert all(sha(RC2/n)==h for n,h in manifest.items())
    protocol=LOG/'protocol.json'
    files=('holdout.py','experiment.py','moyuan_token_memory.py')
    if not protocol.exists():save(protocol,{'utc':time.time(),'code':{n:sha(ROOT/'product'/n) for n in files},'split':sha(LOG/'split.json'),
        'pool':sha(RC2/'product/moyuan_budget_router.py'),'profiles':PROFILES,'weights':WEIGHTS,'bootstrap_clusters':5000,
        'release':'Both undated panels: strictly positive 95% lower bound nDCG gain vs original fixed16 and identical-pool fixed16; observed Recall@10 >= both and cluster lower bound >= -0.01. Large-history P95 below both controls; prior absolute mixed P95 target <=250ms and median <=80. Dated ordering unchanged. No automatic version promotion.'})
    assert all(sha(ROOT/'product'/n)==h for n,h in read(protocol)['code'].items())
    data=readzip(TMP/'inputs.gz');corpus=read(SEAL/'corpora.json');corpus.update(data['external']);models=local_models()
    eq=validate_model(models[1]);print('real Qwen ready, untrimmed probability delta',eq,flush=True)
    if not (LOG/'frozen.json').exists():
        choice=development(data['items']['dev'],corpus,models)
        save(LOG/'frozen.json',{**choice,'protocol':sha(protocol),'native_check':eq})
    frozen=read(LOG/'frozen.json');print('policy frozen',frozen['policy'],flush=True)
    rows=collect(data['items']['test'],corpus,models,frozen['policy'])
    save(LOG/'rankings.gz',rows);save(LOG/'committed.json',{'sha':sha(LOG/'rankings.gz'),'freeze':sha(LOG/'frozen.json'),'utc':time.time()})
    save(LOG/'results.json',grade(rows))
    print('graded',len(rows),flush=True)
if __name__=='__main__':main()
