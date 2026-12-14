"""Calibrate using only previous questions. Replay the four original omissions at the normal scorer."""
from collections import defaultdict
import itertools,statistics,time,gc
import numpy as np,torch
from env5 import *
from shared_eval import local_models,make_index,quality
import moyuan_attributed_memory as mod
from moyuan_evidence_memory import scored_views
def main():
    ds,qs,tags=src.locomo();olds=read(RC4/'logs/replay-final.json')['rows'];loss={r['id']:r for r in olds}
    prev=readzip(RC4/'logs/rankings.gz');dev=sorted([r for r in prev if r['source']=='locomo' and r['kind']=='undated'],key=lambda r:digest('oldcal5'+r['id']))[:60]
    groups=defaultdict(list)
    for k in dict.fromkeys(list(loss)+[r['id'] for r in dev]):groups[qs[k]['group']].append(qs[k])
    model=local_models();allrows=[]
    for g,items in sorted(groups.items(),key=lambda v:(not any(q['id'] in loss for q in v[1]),v[0])):
        ix=make_index(ds[g],model)
        for q in items:
            text,base,probes,cf=mod.retrieve(ix,q['query'],permit(q,ix.documents));raw=[ix.documents[i]['text'] for i in probes];kind=mod.dialogue_kind(raw,text)
            if kind!='named':continue
            at,tr=mod.score_budget(ix.reranker,text,[mod.attributed(t,text) for t in raw],cf,{'easy_tokens':2500,'hard_tokens':2880,'width':200,'minimum':44})
            fixed=ix.reranker.score(text,[ix.rerank_text(i,text) for i in probes]);f=mod.rerank(base,probes,fixed,.85);attr=mod.rerank(base,probes[:len(at)],at,.90);pos={i:j for j,i in enumerate(attr)}
            ids=lambda order:[ix.documents[i]['id'] for i in order]
            row={'id':q['id'],'gold':tags[q['id']]['gold'],'fixed':ids(f[:16]),'attr':ids(attr[:16]),'prob':at,'options':{}}
            if q['id'] in loss:
                rc4,_=scored_views(ix.reranker,text,raw,cf,read(RC4/'logs/frozen.json')['policy'])
                prevorder=mod.rerank(base,probes,rc4,.65)
                row['diagnosis']=[{'record':ix.documents[v]['id'],'fixed_rank':f.index(v)+1,'rc4_rank':prevorder.index(v)+1,
                    'attributed_rank':attr.index(v)+1,'full_score':fixed[n],'rc4_score':rc4[n],'attributed_score':at[n],
                    'gold':ix.documents[v]['id']==loss[q['id']]['evidence']} for n,v in enumerate(probes)]
                target=next(o for o in row['diagnosis'] if o['gold'])
                assert target['rc4_rank']==loss[q['id']]['rc4'] and target['fixed_rank']==loss[q['id']]['pool16']
                print('reproduced',q['query'],target,flush=True)
            for cut,thr,w in itertools.product((0,3,6,9),(.65,.90),(.2,.55,1.0)):
                crowded=sum(s>=thr for s in at)>=cut
                top=sorted(enumerate(f[:10]),key=lambda z:(-(1/(4+z[0])+w/(4+pos[z[1]])),z[0]))
                top=ids([v for j,v in top] if crowded else attr[:10])
                row['options'][str((cut,thr,w))]=[quality(top,row['gold']),int(crowded),q['id'] not in loss or loss[q['id']]['evidence'] in top]
            allrows.append(row)
        ix.close();gc.collect()
    need={r['id'] for r in olds[:2]};assert need<={r['id'] for r in allrows}
    import ast
    table={}
    for key in allrows[0]['options']:
        entries=[r['options'][key] for r in allrows]
        if not all(r['options'][key][2] for r in allrows if r['id'] in need):continue
        a=np.mean([p[0] for p in entries],axis=0);rate=np.mean([p[1] for p in entries])
        table[key]=float(a[0]+.35*a[1]-.015*rate)
    cut,thr,w=ast.literal_eval(max(table,key=table.get))
    selected={'crowded':cut,'positive':thr,'attribution':w}
    save(LOG/'named-development.gz',allrows);print('named selection',selected,flush=True)
    life=read(SEAL/'corpora.json');gold=read(SEAL/'dev_zh.gold.json')
    lifeq={q['id']:q for q in read(SEAL/'dev_zh.queries.json')};groups=defaultdict(list)
    for r in readzip(RC3/'logs/development.gz'):groups[lifeq[r['id']]['group']].append(lifeq[r['id']])
    costs=defaultdict(list);vals=defaultdict(list)
    for g,items in groups.items():
        ix=make_index(life[g],model)
        for q in sorted(items,key=lambda q:digest('rc5dev'+q['id']))[:12]:
            scope=permit(q,ix.documents)
            for hard in sorted((1888,2304,2624),key=lambda n:digest(q['id']+str(n))):
                torch.cuda.synchronize();t=time.perf_counter();text,b,pr,cf=mod.retrieve(ix,q['query'],scope)
                s,_=mod.score_budget(ix.reranker,text,[ix.documents[i]['text'] for i in pr],cf,{'easy_tokens':hard-192,'hard_tokens':hard,'width':192,'minimum':36})
                torch.cuda.synchronize();costs[hard].append((time.perf_counter()-t)*1000)
                for weight in (.65,.85,1.):
                    ids=[ix.documents[i]['id'] for i in mod.rerank(b,pr[:len(s)],s,weight)[:10]]
                    vals[hard,weight].append(quality(ids,gold[q['id']]))
        ix.close();gc.collect()
    p95={k:float(np.quantile(v,.95)) for k,v in costs.items()}
    eligible=[k for k in vals if p95[k[0]]<=218] or [k for k in vals if k[0]==min(p95,key=p95.get)]
    hard,weight=max(eligible,key=lambda k:np.mean(vals[k],axis=0)@[1,.35]-.00005*p95[k[0]])
    policy={**selected,'hard':hard,'easy':hard-192,'weight':weight}
    replay=[]
    for r in olds:
        q=qs[r['id']];ix=make_index(ds[q['group']],model);order,tr=mod.ranked(ix,q['query'],permit(q,ix.documents),policy)
        ids=[ix.documents[i]['id'] for i in order];assert [d['id'] for d in mod.search(ix,q['query'],allowed=permit(q,ix.documents),policy=policy)]==ids[:10]
        replay.append({**r,'rc5':ids.index(r['evidence'])+1,'trace':tr});ix.close()
    assert all(r['rc5']<=10 for r in replay[:2])
    save(LOG/'replay.json',replay)
    save(LOG/'frozen.json',{'policy':policy,'utc':time.time(),'named_dev':len(allrows),'life_dev':len(next(iter(costs.values()))),
          'p95':p95,'named_table':table,'life_scores':{str(k):np.mean(v,axis=0).tolist() for k,v in vals.items()},
          'module':sha(ROOT/'product/moyuan_attributed_memory.py'),'development':sha(Path(__file__))})
    print('frozen',policy,'life p95',p95,'repaired',[r['rc5'] for r in replay],flush=True)
if __name__=='__main__':main()
