"""Pre-open secondary policy, using development labels and leave-one-world-out comparisons."""
from collections import defaultdict
import statistics
import time
from shared_eval import LOG,TMP,ROOT,SEAL,read,sha,write,quality
from moyuan_adaptive_zh import expand,feature
def main():
    assert not (LOG/'opened.json').exists()
    data=read(TMP/'public-inputs.json');corpus=data['groups']
    qmap={q['id']:q for key in ('dev','life_dev') for q in data['questions'][key]}
    gold=read(TMP/'dev-labels.json');gold.update(read(SEAL/'dev_zh.gold.json'))
    dev=read(LOG/'development-rankings.json')
    options=[(a,w) for a in ('direct','expert','neural8','neural16') for w in (0,.22,.4)]
    byworld={};examples=[]
    for r in dev:
        q=qmap[r['id']];g=r['group']
        if g in corpus:
            docs=corpus[g];ix=byworld.setdefault(g,{d['id']:i for i,d in enumerate(docs)})
            allowed=[i for i,d in enumerate(docs) if d['metadata']['owner']==g and d['metadata']['thread']==q['thread'] and d['metadata']['turn']<=q['cutoff']]
        scores=[]
        for route,weight in options:
            got=r[route]['ids']
            if weight and g in corpus:
                ranked=expand(docs,[ix[i] for i in got],allowed,weight)
                got=[docs[i]['id'] for i in ranked[:10]]
            nd,rc=quality(got,gold[r['id']]);scores.append(nd+.20*rc-.00012*min(750,r[route]['ms']))
        examples.append((q,r,scores))
    splits=[('none',0),('continuity',0),*[('visible',t) for t in (16,32,64,128,512)],*[('length',t) for t in (16,32,64)]]
    import numpy as np
    values=np.asarray([v for q,r,v in examples]);worlds=np.asarray([r['group'] for q,r,v in examples])
    solutions=[]
    for attribute,threshold in splits:
        side=np.asarray([feature(attribute,q['query'],r['permitted'])<=threshold for q,r,v in examples])
        def train(mask):
            global_score=values[mask].mean(axis=0)
            opts=[]
            for take in (side,~side):
                sub=values[mask&take]
                est=(sub.sum(axis=0)+8*global_score)/(8+len(sub))
                opts.append(int(np.argmax(est)))
            return opts
        if attribute!='none' and min(sum(side),sum(~side))<10:continue
        held=np.zeros(len(examples))
        for w in sorted(set(worlds)):
            mask=worlds!=w;left,right=train(mask)
            for cond,opt in ((side,left),(~side,right)):held[(~mask)&cond]=values[(~mask)&cond,opt]
        opts=train(np.ones(len(values),dtype=bool))
        solutions.append({'feature':attribute,'threshold':threshold,'cv_utility':float(held.mean()),'left':options[opts[0]],'right':options[opts[1]]})
    maxu=max(v['cv_utility'] for v in solutions)
    winner=next(v for v in solutions if v['cv_utility']>=maxu-.002)
    out={'policy':{k:winner[k] for k in ('feature','threshold','left','right')},'options':solutions,'dev_n':len(examples),
        'time':time.time(),'inputs':{k:sha(ROOT/'product'/k) for k in ('fit_adaptive.py','moyuan_adaptive_zh.py','moyuan_route3.py','run_adaptive.py')},
        'design':'Pre-registered before primary label opening. Score ordered neighbors from the same authorized session; group-out CV uses only development outcomes. Dev accuracy/latency originated in two-batch host search; this variant uses a single neural batch which is validated online.'}
    assert not (LOG/'opened.json').exists()
    write(LOG/'adaptive-frozen.json',out);print(out['policy'])
if __name__=='__main__':main()

