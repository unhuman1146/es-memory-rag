"""Freeze routes on development worlds, commit blind rankings, then open the evidence key."""
import collections
import json
import random
import statistics
import time
from shared_eval import LOG, TMP, ROOT, PREV, SEAL, POLICY, local_models, make_index, quality, read, sha, write
from moyuan_chinese import chinese_search
from moyuan_route3 import OPTIONS,bucket,search

def metrics(rows,gold,arm):
    import numpy as np
    values=[quality(r[arm]['ids'],gold[r['id']]) for r in rows]
    lat=[r[arm]['ms'] for r in rows]
    return dict(n=len(rows),ndcg=statistics.mean(x for x,y in values),recall=statistics.mean(y for x,y in values),median=float(np.median(lat)),
        p95=float(np.quantile(lat,.95)),pairs=statistics.mean(r[arm]['pairs'] for r in rows))
def comparison(rows,gold,arm,other):
    import numpy as np
    grouped=collections.defaultdict(list)
    for r in rows:
        g=gold[r['id']];grouped[r['group']].append(quality(r[arm]['ids'],g)[0]-quality(r[other]['ids'],g)[0])
    means=[statistics.mean(vals) for vals in grouped.values()]
    sizes=np.array([len(v) for v in grouped.values()]);sums=np.array(means)*sizes
    samples=np.random.default_rng(48117).integers(0,len(sizes),size=(10000,len(sizes)))
    interval=np.quantile(sums[samples].sum(axis=1)/sizes[samples].sum(axis=1),[.025,.975])
    return {'delta':sum(sums)/sum(sizes),'ci95':interval.tolist(),'clusters':len(sizes)}
def pick(rows,gold):
    choices={};stats={}
    for kind in ('plain','continuity'):
        subs=[r for r in rows if r['kind']==kind]
        if not subs:choices[kind]='neural16';continue
        stats[kind]={}
        for arm in OPTIONS:
            v=metrics(subs,gold,arm);allv=metrics(rows,gold,arm)
            # Smooth small buckets using global development quality, capped at 12 pseudoqueries.
            n=len(subs);pseudo=12
            v['utility']=(n*(v['ndcg']+.2*v['recall'])+pseudo*(allv['ndcg']+.2*allv['recall']))/(n+pseudo)
            stats[kind][arm]=v
        best=max(v['utility'] for v in stats[kind].values())
        near=[a for a,v in stats[kind].items() if v['utility']>=best-.006]
        choices[kind]=min(near,key=lambda a:stats[kind][a]['p95'])
    return choices,stats
def main():
    import gc
    import torch
    frozen=read(LOG/'split.json');assert sha(TMP/'public-inputs.json')==frozen['input_hash']
    protocol={'split':sha(LOG/'split.json'),'code':{name:sha(ROOT/'product'/name) for name in ('experiment.py','shared_eval.py','moyuan_route3.py','prepare.py')},
        'old_policy':sha(POLICY),'timestamp':time.time(),'routes':list(OPTIONS),
        'selection':'within each undated query class, shrink nDCG + .2 Recall toward global development mean (12 pseudoqueries); within .006 of best choose lowest P95',
        'gates':'fresh undated nDCG gain vs previous and vs fixed16, paired-world 95% lower bound above zero. Date regression nDCG >= previous-.005 and Recall >= previous-.01. Personal date/undated combined warm median<=80 and P95<=250. General and English routing unchanged. Answer success judged by separate official HY4 calls.'}
    write(LOG/'protocol.json',protocol)
    data=read(TMP/'public-inputs.json');life=read(SEAL/'corpora.json');models=local_models();params=None
    def evaluate(phase,names,arms):
        grouped=collections.defaultdict(list)
        for source in names:
            for q in data['questions'][source]:grouped[q['group']].append((source,q))
        output=[]
        for group,items in sorted(grouped.items()):
            lf=group in life;docs=life[group] if lf else data['groups'][group]
            index=make_index(docs,models)
            for i in range(len(docs)):index.rerank_text(i,'')
            for j,(source,q) in enumerate(items):
                if lf:allowed=[i for i,d in enumerate(docs) if d['metadata']['turn']<q['cutoff'] and d['metadata'].get('owner',group)==group]
                else:allowed=[i for i,d in enumerate(docs) if d['metadata']['owner']==group and d['metadata']['thread']==q['thread'] and d['metadata']['turn']<=q['cutoff']]
                valid={docs[i]['id'] for i in allowed}
                rec={'id':q['id'],'group':group,'source':source,'kind':bucket(q['query']),'permitted':len(allowed)}
                if phase=='dev' and rec['kind']=='dated':continue
                order=list(arms);random.Random(2473+j//len(arms)).shuffle(order);rot=j%len(arms);order=order[rot:]+order[:rot]
                for name in order:
                    before=models[1].pairs_scored;torch.cuda.synchronize();t=time.perf_counter()
                    if name=='fixed16':out=index.search(q['query'],limit=10,allowed=allowed,route='probe16')
                    elif name=='previous':out=chinese_search(index,q['query'],limit=10,allowed=allowed,preset='hybrid')
                    else:out=search(index,q['query'],allowed=allowed,policy=params,forced=None if name=='candidate' else name)
                    torch.cuda.synchronize();elapsed=1000*(time.perf_counter()-t);ids=[d['id'] for d in out]
                    assert len(ids)==len(set(ids))<=10 and set(ids)<=valid
                    rec[name]={'ids':ids,'ms':elapsed,'pairs':models[1].pairs_scored-before,'route':index.last_trace['selected']}
                output.append(rec)
            print(phase,group,len(output),flush=True);index.close();del index;gc.collect()
        return output
    development=evaluate('dev',('dev','life_dev'),OPTIONS)
    write(LOG/'development-rankings.json',development)
    assert sha(TMP/'dev-labels.json')==frozen['label_hashes']['dev-labels.json']
    gold=read(TMP/'dev-labels.json');gold.update(read(SEAL/'dev_zh.gold.json'))
    params,stats=pick(development,gold)
    write(LOG/'selection.json',{'routes':params,'development':stats,'dev_commit':sha(LOG/'development-rankings.json'),'time':time.time()})
    print('FROZEN',params,flush=True)
    arms=['previous','fixed16','candidate']
    records=evaluate('blind',('date_reg','undated_reg','blind','transfer'),arms)
    write(LOG/'rankings.json',records)
    write(LOG/'committed.json',{'rankings':sha(LOG/'rankings.json'),'selection':sha(LOG/'selection.json'),'time':time.time()})
    for k in ('blind','transfer'):assert sha(TMP/(k+'-labels.json'))==frozen['label_hashes'][k+'-labels.json']
    write(LOG/'opened.json',{'commit':sha(LOG/'committed.json'),'time':time.time()})
    gold=read(SEAL/'test_zh.gold.json')
    for k in ('blind','transfer'):gold.update(read(TMP/(k+'-labels.json')))
    out={}
    for name,subs in [('fresh_all',[r for r in records if r['source'] in ('blind','transfer')]),
                      ('fresh_undated',[r for r in records if r['source'] in ('blind','transfer') and r['kind']!='dated']),
                      ('fresh_dated',[r for r in records if r['source'] in ('blind','transfer') and r['kind']=='dated']),
                      ('life_all',[r for r in records if r['source'] in ('date_reg','undated_reg')])]+[(k,[r for r in records if r['source']==k]) for k in ('blind','transfer','date_reg','undated_reg')]:
        if subs:out[name]={'arms':{a:metrics(subs,gold,a) for a in arms},'delta':{a:comparison(subs,gold,'candidate',a) for a in arms[:2]}}
    previous=out['date_reg']['arms']['previous'];candidate=out['date_reg']['arms']['candidate'];perf=out['life_all']['arms']['candidate']
    out['gates']={'fresh_above_previous':out['fresh_undated']['delta']['previous']['ci95'][0]>0,
        'fresh_above_fixed16':out['fresh_undated']['delta']['fixed16']['ci95'][0]>0,
        'dated_quality':candidate['ndcg']>=previous['ndcg']-.005 and candidate['recall']>=previous['recall']-.01,
        'personal_median':perf['median']<=80,'personal_p95':perf['p95']<=250}
    write(LOG/'result.json',out)
if __name__=='__main__':main()

