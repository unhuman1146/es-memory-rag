"""Calibrate on previous questions only; commit all new rankings before opening test judgments."""
import collections,gc,itertools,statistics,time
import numpy as np
import torch
from support import *
from shared_eval import local_models,make_index,quality
from moyuan_budget_router import retrieve,rerank,search as previous_pool
from moyuan_token_memory import search as rc3_search
from moyuan_evidence_memory import search,scored_views
from model_check import validate
prior_eval=load_file('pinned_rc3_analysis',RC3/'product/experiment.py')
P3=read(RC3/'logs/frozen.json')['policy']
P2={**read(RC2/'logs/frozen.json')['policy'],'easy':2,'medium':2}
OPTIONS=[{'record_tokens':2320,'dialogue_tokens':2992,'max_width':288,'share':.22},
         {'record_tokens':2480,'dialogue_tokens':3472,'max_width':352,'share':.32},
         {'record_tokens':2688,'dialogue_tokens':3968,'max_width':416,'share':.26},
         {'record_tokens':2480,'dialogue_tokens':3472,'max_width':352,'share':0.}]
WEIGHTS=(.65,.85,1.)
def prepare_index(docs,models):
    ix=make_index(docs,models)
    for i in range(len(docs)):ix.rerank_text(i,'')
    return ix
def train(data,corpus,models):
    dev=list(data['dev'])
    life={q['id']:q for q in read(SEAL/'dev_zh.queries.json')}
    gold=read(SEAL/'dev_zh.gold.json');olddev=readzip(RC3/'logs/development.gz')
    groups=collections.defaultdict(list)
    for r in olddev:groups[life[r['id']]['group']].append(life[r['id']])
    for g,rows in groups.items():
        for q in sorted(rows,key=lambda q:digest('rc4-life-dev:'+q['id']))[:10]:
            dev.append({'q':dict(q,source='life',kind='undated'),'gold':gold[q['id']]})
    outputs=[];lost=collections.defaultdict(set)
    for r in read(LOG/'misses.json')['rows']:lost[r['qid']].add(r['record_id'])
    for g,items in itertools.groupby(sorted(dev,key=lambda d:d['q']['group']),lambda d:d['q']['group']):
        ix=prepare_index(corpus[g],models)
        for item in items:
            q=item['q'];text,base,probes,conf=retrieve(ix,q['query'],permit(q,ix.documents))
            raw=[ix.documents[i]['text'] for i in probes]
            ctrl=models[1].score(text,[ix.rerank_text(i,text) for i in probes])
            ranked=rerank(base,probes,ctrl,.85)
            row={'id':q['id'],'source':q['source'],'group':g,'fixed':quality([ix.documents[i]['id'] for i in ranked[:10]],item['gold']),'options':{}}
            for i in sorted(range(len(OPTIONS)),key=lambda n:digest(q['id']+str(n))):
                scores,trace=scored_views(ix.reranker,text,raw,conf,OPTIONS[i])
                for w in WEIGHTS:
                    ids=[ix.documents[j]['id'] for j in rerank(base,probes[:len(scores)],scores,w)[:10]]
                    row['options'][f'{i}/{w}']={'scores':quality(ids,item['gold']),'tokens':trace['padded_tokens'],
                        'recovered':sorted(lost[q['id']].intersection(ids))}
            outputs.append(row)
        ix.close();gc.collect();print('development',g,len(outputs),flush=True)
    def select(rows):
        table={}
        for key in rows[0]['options']:
            measure={}
            for src in ('locomo','life'):
                sub=[r for r in rows if r['source']==src]
                scores=np.mean([r['options'][key]['scores'] for r in sub],axis=0)
                fixed=np.mean([r['fixed'] for r in sub],axis=0)
                measure[src]={'ndcg':float(scores[0]),'recall':float(scores[1]),'recall_delta':float(scores[1]-fixed[1]),
                              'tokens':statistics.mean(r['options'][key]['tokens'] for r in sub)}
            table[key]=measure
        # Prioritize recovering conversational evidence. Break near ties on macro ranking and cost.
        floor=min(0.,max(v['locomo']['recall_delta'] for v in table.values()))-.0025
        eligible=[k for k,v in table.items() if v['locomo']['recall_delta']>=floor]
        def utility(k):
            a,b=table[k]['locomo'],table[k]['life']
            return .7*a['ndcg']+.3*b['ndcg']+.15*b['recall_delta']-.000008*(a['tokens']+b['tokens'])/2
        return max(eligible,key=utility),table
    k,table=select(outputs);i,w=k.split('/')
    replay={r['id']:r['options'][k]['recovered'] for r in outputs if r['id'] in lost and lost[r['id']]}
    save(LOG/'development.gz',outputs)
    return {'utc':time.time(),'key':k,'policy':{**OPTIONS[int(i)],'weight':float(w)},'dev':len(outputs),'table':table,'replay':replay,
            'leave_dialogue_out':[select([r for r in outputs if r['group']!=g])[0] for g in sorted({r['group'] for r in outputs if r['source']=='locomo'})]}
def collect(items,corpus,model,policy):
    shape=[]
    handle=model[1]._model.model.register_forward_pre_hook(lambda m,args,kw:shape.append(tuple(kw['input_ids'].shape)),with_kwargs=True)
    rows=[]
    try:
        for g,qlist in itertools.groupby(sorted(items,key=lambda q:q['group']),lambda q:q['group']):
            cache=TMP/('r-'+digest(g)[:24]+'.gz')
            if cache.exists():rows.extend(readzip(cache));continue
            ix=prepare_index(corpus[g],model);batch=[]
            for q in qlist:
                allowed=permit(q,ix.documents);valid={ix.documents[i]['id'] for i in allowed}
                arms={'token':lambda:search(ix,q['query'],allowed=allowed,policy=policy),'rc3':lambda:rc3_search(ix,q['query'],allowed=allowed,policy=P3)}
                if q['kind']=='undated':arms['pool16']=lambda:previous_pool(ix,q['query'],allowed=allowed,policy=P2)
                r={k:q[k] for k in ('id','source','kind','group')};r['visible']=len(allowed)
                repeat=int(digest('rc4-repeat:'+q['id'])[:8],16)%4==0
                for rep in range(1+int(repeat)):
                    for arm in sorted(arms,key=lambda n:digest('rc4-arms:'+str(rep)+q['id']+n)):
                        shape.clear();before=model[1].pairs_scored;torch.cuda.synchronize();t=time.perf_counter()
                        got=arms[arm]();torch.cuda.synchronize();ms=(time.perf_counter()-t)*1000
                        ids=[d['id'] for d in got];tokens=sum(n*l for n,l in shape)
                        assert len(ids)==len(set(ids))<=10 and set(ids)<=valid
                        if arm=='token' and q['kind']=='undated':assert tokens==ix.last_trace['padded_tokens']<=ix.last_trace['budget']
                        if rep:
                            assert r[arm]['ids']==ids and r[arm]['tokens']==tokens
                            r[arm]['repeat_ms']=ms
                        else:
                            r[arm]={'ids':ids,'ms':ms,'tokens':tokens,'pairs':model[1].pairs_scored-before}
                            if arm=='token' and q['kind']=='undated':r[arm]['trace']=ix.last_trace.copy()
                batch.append(r)
            save(cache,batch);rows.extend(batch);ix.close();gc.collect()
            if not g.startswith('lme-') or len(rows)%5==0:print('committing groups',g,len(rows),flush=True)
    finally:handle.remove()
    return rows
def grade(rows):
    keys={**readzip(TMP/'local-gold.gz'),**readzip(TMP/'external-gold.gz')};assert set(keys)=={r['id'] for r in rows}
    result={}
    for src in ('life','locomo','longmem'):
        for kind in ('undated','dated','all'):
            sub=[r for r in rows if r['source']==src and (kind=='all' or r['kind']==kind)]
            if not sub:continue
            arms=[n for n in ('token','pool16','rc3') if all(n in r for r in sub)]
            ds={a:prior_eval.paired(sub,keys,a) for a in arms if a!='token'}
            m={'arms':{a:prior_eval.measure(sub,keys,a) for a in arms},'delta':ds,
               'visible':[min(r['visible'] for r in sub),max(r['visible'] for r in sub)],'same_rc3':sum(r['token']['ids']==r['rc3']['ids'] for r in sub)}
            reps=[r for r in sub if 'repeat_ms' in r['token']]
            m['repeat']={a:{'n':len(reps),'p95':float(np.quantile([r[a]['repeat_ms'] for r in reps],.95))} for a in arms} if reps else {}
            result[src+'_'+kind]=m
    return result
def main():
    local=read(LOG/'local-split.json');ext=read(LOG/'external-split.json')
    assert all(sha(TMP/k)==v for s in (local,ext) for k,v in s['hashes'].items())
    assert all(sha(RC3/n)==h for n,h in read(RC3/'SHA256SUMS.json').items())
    files=['source.py','support.py','moyuan_evidence_memory.py','model_check.py','bench.py']
    protocol=LOG/'protocol.json'
    if not protocol.exists():save(protocol,{'utc':time.time(),'code':{n:sha(ROOT/'product'/n) for n in files},'split':[sha(LOG/'local-split.json'),sha(LOG/'external-split.json')],
        'pool_hash':sha(RC2/'product/moyuan_budget_router.py'),'diagnosis':sha(LOG/'misses.json'),'candidates':OPTIONS,'weights':WEIGHTS,
        'selection':'old LoCoMo Recall within .0025 of feasible fixed16, then macro nDCG and cost with old Life development. No fresh judgments for tuning.',
        'gates':'each undated panel: nDCG cluster 95% lower bound above zero vs same-pool fixed16; macro Recall not lower on points and CI lower >= -.01. Large LifeBench undated and mixed P95 <250ms; publish other Chinese P95 separately. Dated results identical to RC3. No promotion from diagnosis.'})
    assert all(sha(ROOT/'product'/n)==h for n,h in read(protocol)['code'].items())
    localdata=readzip(TMP/'local-input.gz');external=readzip(TMP/'external.gz')
    corpus=read(SEAL/'corpora.json');corpus.update(localdata['corpus']);corpus.update(external['corpus'])
    model=local_models();check=validate(model[1]);print('checked real model',check['max_probability_error'],flush=True)
    frozen=LOG/'frozen.json'
    if not frozen.exists():save(frozen,{**train(localdata,corpus,model),'protocol':sha(protocol),'model_check':check})
    policy=read(frozen)['policy'];print('frozen',policy,flush=True)
    rows=collect(localdata['test']+external['test'],corpus,model,policy)
    save(LOG/'rankings.gz',rows);save(LOG/'committed.json',{'sha':sha(LOG/'rankings.gz'),'freeze':sha(frozen),'utc':time.time()})
    save(LOG/'results.json',grade(rows));print('graded',len(rows),flush=True)
if __name__=='__main__':main()
