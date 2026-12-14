"""Run fixed development-selected secondary policy unchanged on the same blind populations."""
import collections
import gc
import time
from shared_eval import LOG,TMP,ROOT,SEAL,read,sha,write,digest,local_models,make_index
from experiment import metrics,comparison
from moyuan_adaptive_zh import adaptive_search
def main():
    import torch
    freeze=read(LOG/'adaptive-frozen.json')
    assert freeze['time']<read(LOG/'opened.json')['time']
    assert all(sha(ROOT/'product'/name)==h for name,h in freeze['inputs'].items())
    policy=freeze['policy'];model=local_models()
    primary={r['id']:r for r in read(LOG/'rankings.json')};data=read(TMP/'public-inputs.json')
    corpus=read(SEAL/'corpora.json');corpus.update(data['groups'])
    groups=collections.defaultdict(list)
    for part in ('blind','transfer','date_reg','undated_reg'):
        for q in data['questions'][part]:groups[q['group']].append(q)
    result=[];paired=[]
    for g,questions in sorted(groups.items()):
        docs=corpus[g];index=make_index(docs,model)
        for i in range(len(docs)):index.rerank_text(i,'')
        for q in questions:
            key=q['id'];p=primary[key]
            if p['source'].endswith('_reg'):allowed=[i for i,d in enumerate(docs) if d['metadata']['turn']<q['cutoff'] and d['metadata'].get('owner',g)==g]
            else:allowed=[i for i,d in enumerate(docs) if d['metadata']['owner']==g and d['metadata']['thread']==q['thread'] and d['metadata']['turn']<=q['cutoff']]
            assert len(allowed)==p['permitted'];valid={docs[i]['id'] for i in allowed}
            compare=int(digest('compare'+key)[:8],16)%4==0
            order=['adaptive','fixed16'] if compare else ['adaptive']
            if compare and int(digest(key)[:8],16)%2:order.reverse()
            measured={}
            for arm in order:
                before=model[1].pairs_scored;torch.cuda.synchronize();start=time.perf_counter()
                if arm=='adaptive':out=adaptive_search(index,q['query'],allowed=allowed,policy=policy)
                else:out=index.search(q['query'],allowed=allowed,limit=10,route='probe16')
                torch.cuda.synchronize();elapsed=1000*(time.perf_counter()-start)
                ids=[d['id'] for d in out];assert set(ids)<=valid and len(ids)==len(set(ids))<=10
                measured[arm]={'ids':ids,'ms':elapsed,'pairs':model[1].pairs_scored-before,'route':index.last_trace['selected']}
            if compare:paired.append({'id':key,'same_fixed':measured['fixed16']['ids']==p['fixed16']['ids'],'fixed_ms':measured['fixed16']['ms'],'new_ms':measured['adaptive']['ms']})
            result.append({**p,'candidate':measured['adaptive']})
        index.close();gc.collect();print(g,len(result),flush=True)
    assert len(result)==len(primary)
    write(LOG/'adaptive-rankings.json',result);write(LOG/'adaptive-committed.json',{'sha':sha(LOG/'adaptive-rankings.json'),'time':time.time(),'freeze':sha(LOG/'adaptive-frozen.json')})
    gold=read(SEAL/'test_zh.gold.json')
    for split in ('blind','transfer'):gold.update(read(TMP/(split+'-labels.json')))
    out={}
    for k,sub in [('fresh_all',[r for r in result if not r['source'].endswith('_reg')]),
        ('fresh_dated',[r for r in result if not r['source'].endswith('_reg') and r['kind']=='dated']),
        ('fresh_undated',[r for r in result if not r['source'].endswith('_reg') and r['kind']!='dated']),
        ('life_all',[r for r in result if r['source'].endswith('_reg')])]+[(k,[r for r in result if r['source']==k]) for k in ('date_reg','undated_reg','blind','transfer')]:
        if sub:out[k]={'arms':{a:metrics(sub,gold,a) for a in ['candidate','previous','fixed16']},'delta':{a:comparison(sub,gold,'candidate',a) for a in ('previous','fixed16')}}
    out['paired_timing']=paired
    write(LOG/'adaptive-result.json',out)
if __name__=='__main__':main()

