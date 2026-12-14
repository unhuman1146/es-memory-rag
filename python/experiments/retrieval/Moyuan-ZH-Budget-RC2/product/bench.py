"""Select a confidence policy on development worlds and compare live, paired baselines."""
import collections
import gc
import itertools
import statistics
import time
from data import LOG,ROOT,TMP,PRIOR,SEAL,read,readzip,save,sha,digest,fingerprint
from shared_eval import local_models,make_index,quality
from moyuan_route3 import bucket,search as prior_fast
from moyuan_adaptive_zh import adaptive_search
from moyuan_budget_router import budget,rerank,retrieve,search
from experiment import comparison,metrics
import numpy as np
import torch

def permit(q,docs):
    if q['src']=='world':
        return [i for i,d in enumerate(docs) if d['metadata']['owner']==q['group'] and d['metadata']['thread']==q['thread'] and d['metadata']['turn']<=q['cutoff']]
    return [i for i,d in enumerate(docs) if d['metadata'].get('owner',q['group'])==q['group'] and d['metadata']['turn']<q['cutoff']]

def fit(rows):
    def select(cases):
        best=None
        for low,high,weight in itertools.product((.25,.40,.55,.70),(.50,.65,.80,.95),(0.65,0.85,1.0)):
            if low>=high:continue
            p={'medium':low,'easy':high,'weight':weight}
            utilities=[]
            for r in cases:
                n=budget(r['conf'],p)
                nd,rc=r['choices'][f'{n}/{weight}']
                utilities.append(nd+.20*rc-.018*min(r['available'],n)/16)
            value=statistics.mean(utilities)
            if best is None or value>best[0]:best=(value,p)
        return best[1]
    worlds=sorted({r['group'] for r in rows});cv=[]
    for g in worlds:
        p=select([r for r in rows if r['group']!=g])
        hold=[r for r in rows if r['group']==g]
        cv.extend(r['choices'][f"{budget(r['conf'],p)}/{p['weight']}"][0] for r in hold)
    return select(rows),statistics.mean(cv)

def targets(q):
    return q['src'] in ('long','world') and bucket(q['query'])!='dated'

def development(models,corpora,items):
    gold=readzip(TMP/'dev-gold.json.gz')
    groups=collections.defaultdict(list)
    for q in items:
        if targets(q):groups[q['group']].append(q)
    out=[]
    for group,qs in sorted(groups.items()):
        checkpoint=TMP/('dev-'+digest(group)[:16]+'.json.gz')
        if checkpoint.exists():
            out.extend(readzip(checkpoint));continue
        index=make_index(corpora[group],models);batch=[]
        for q in qs:
            ix=permit(q,index.documents);text,base,probes,confidence=retrieve(index,q['query'],ix)
            raw=index.reranker.score(text,[index.rerank_text(i,text) for i in probes])
            values={}
            for n,w in itertools.product((4,8,16),(.65,.85,1.0)):
                order=rerank(base,probes[:n],raw[:n],w)
                ids=[index.documents[i]['id'] for i in order[:10]]
                values[f'{n}/{w}']=quality(ids,gold[q['id']])
            batch.append({'id':q['id'],'group':group,'conf':confidence,'available':len(probes),'choices':values})
        save(checkpoint,batch);out.extend(batch);index.close();gc.collect()
        print('development',group,len(out),flush=True)
    p,held=fit(out)
    save(LOG/'development.json.gz',out)
    return {'policy':p,'development':len(out),'group_OUT_ndcg':held,'dev_budgets':dict(collections.Counter(budget(r['conf'],p) for r in out)),
            'inputs':{n:sha(ROOT/'product'/n) for n in ['data.py','moyuan_budget_router.py','bench.py']},'split':sha(LOG/'split.json'),'utc':time.time()}

def evaluation(models,corpora,items,policy):
    old=read(PRIOR/'logs/adaptive-frozen.json')['policy'];groups=collections.defaultdict(list);allrows=[]
    for q in items:groups[q['group']].append(q)
    for group,qs in sorted(groups.items(),key=lambda kv:(kv[1][0]['src']!='world',kv[1][0]['src']=='english',kv[0])):
        checkpoint=TMP/('test-'+digest(group)[:16]+'.json.gz')
        if checkpoint.exists():
            allrows.extend(readzip(checkpoint));continue
        index=make_index(corpora[group],models)
        for i in range(len(index.documents)):index.rerank_text(i,'')
        rows=[]
        for q in qs:
            scope=permit(q,index.documents);valid={index.documents[i]['id'] for i in scope}
            arms={'new':lambda:search(index,q['query'],allowed=scope,policy=policy),
                  'fixed16':lambda:index.search(q['query'],allowed=scope,route='probe16',limit=10),
                  'previous':lambda:adaptive_search(index,q['query'],allowed=scope,policy=old)}
            if targets(q):
                arms['hybrid']=lambda:prior_fast(index,q['query'],allowed=scope,forced='direct')
                arms['same_pool16']=lambda:search(index,q['query'],allowed=scope,policy={'easy':2,'medium':2,'weight':policy['weight']})
            row={'id':q['id'],'group':group,'source':q['src'],'kind':'undated' if targets(q) else q['src'] if q['src']!='world' else 'date','visible':len(scope)}
            for arm in sorted(arms,key=lambda a:digest('arm-'+q['id']+a)):
                before=models[1].pairs_scored;torch.cuda.synchronize();t=time.perf_counter()
                result=arms[arm]();torch.cuda.synchronize();elapsed=(time.perf_counter()-t)*1000
                ids=[d['id'] for d in result]
                assert len(ids)==len(set(ids))<=10 and set(ids)<=valid
                row[arm]={'ids':ids,'ms':elapsed,'pairs':models[1].pairs_scored-before,'route':index.last_trace['selected']}
                if 'confidence' in index.last_trace:row[arm]['confidence']=index.last_trace['confidence']
            rows.append(row)
        save(checkpoint,rows);allrows.extend(rows);index.close();gc.collect()
        print('held out',group,len(allrows),flush=True)
    return allrows

def grade(rows):
    gold=readzip(TMP/'test-gold.json.gz')
    assert {r['id'] for r in rows}==set(gold)
    groups={'world_undated':[r for r in rows if r['source']=='world' and r['kind']=='undated'],
            'world_dated':[r for r in rows if r['source']=='world' and r['kind']=='date'],
            'long_undated':[r for r in rows if r['source']=='long'],'long_dated':[r for r in rows if r['source']=='date'],
            'long_mixed':[r for r in rows if r['source'] in ('long','date')],
            'english':[r for r in rows if r['source']=='english']}
    groups['small_hard']=[r for r in groups['world_undated'] if r['new']['confidence']<read(LOG/'frozen.json')['policy']['medium']]
    results={}
    for key,sub in groups.items():
        if not sub:continue
        arms=[a for a in ('new','fixed16','previous','hybrid','same_pool16') if all(a in r for r in sub)]
        results[key]={'arms':{a:metrics(sub,gold,a) for a in arms},'diff':{a:comparison(sub,gold,'new',a) for a in arms if a!='new'},
                      'budgets':dict(collections.Counter(r['new']['route'] for r in sub)),'scope_range':[min(r['visible'] for r in sub),max(r['visible'] for r in sub)],
                      'previous_exact':sum(r['new']['ids']==r['previous']['ids'] for r in sub)}
    return results

def main():
    split=read(LOG/'split.json')
    assert all(sha(TMP/n)==h for n,h in split['hashes'].items())
    protocol=LOG/'protocol.json'
    if not protocol.exists():save(protocol,{'split':sha(LOG/'split.json'),'code':{n:sha(ROOT/'product'/n) for n in ['data.py','bench.py','moyuan_budget_router.py']},'utc':time.time(),
        'selection':'Development only: maximize nDCG+.20 recall-.018 actual pairs/16, estimate by leaving whole worlds out. Single batched forward. Every arm reruns encoding, recall and ranking. Cache entries zero.',
        'release_gate':'fresh undated paired world bootstrap lower CI >0 against original fixed16 and previous; no dated metric regression; large mixed median<=80ms and P95<=250ms; same English ranking; real reader results.'})
    assert all(sha(ROOT/'product'/n)==h for n,h in read(protocol)['code'].items())
    data=readzip(TMP/'inputs.json.gz');corpora=read(SEAL/'corpora.json');corpora.update(data['docs'])
    models=local_models();print('models ready',flush=True)
    if not (LOG/'frozen.json').exists():save(LOG/'frozen.json',development(models,corpora,data['items']['dev']))
    frozen=read(LOG/'frozen.json');print('frozen',frozen['policy'],flush=True)
    rows=evaluation(models,corpora,data['items']['test'],frozen['policy'])
    save(LOG/'rankings.json.gz',rows)
    save(LOG/'committed.json',{'sha':sha(LOG/'rankings.json.gz'),'frozen':sha(LOG/'frozen.json'),'utc':time.time()})
    results=grade(rows);save(LOG/'results.json',results)
    print({k:round(v['arms']['new']['ndcg'],4) for k,v in results.items()},flush=True)
if __name__=='__main__':main()
