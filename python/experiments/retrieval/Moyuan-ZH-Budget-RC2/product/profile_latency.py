"""Measure two warm index examples, separately from the blind release timings."""
from collections import defaultdict
import gc
import statistics
import time
from data import LOG,TMP,SEAL,read,readzip,save,digest
from shared_eval import local_models,make_index
from bench import permit,targets
import moyuan_budget_router as router
import torch

def main():
    data=readzip(TMP/'inputs.json.gz');corpus=read(SEAL/'corpora.json');corpus.update(data['docs'])
    qs=data['items']['test'];rows={r['id']:r for r in readzip(LOG/'rankings.json.gz')}
    model=local_models();policy=read(LOG/'frozen.json')['policy']
    panels={}
    for kind in ('world','long'):
        groups=defaultdict(list)
        for q in qs:
            if q['src']==kind and targets(q):groups[q['group']].append(q)
        eligible=[g for g in groups if len(groups[g])>=4]
        group=sorted(eligible,key=lambda g:digest('latency-decomposition-'+g))[0]
        index=make_index(corpus[group],model)
        for i in range(len(index.documents)):index.rerank_text(i,'')
        serial=sorted(groups[group],key=lambda q:digest('profile-'+q['id']))[:4]
        measurements=[]
        for q in serial:
            allowed=permit(q,index.documents)
            measured={}
            def wrap(obj,method,key):
                old=getattr(obj,method)
                def timed(*args,**kwargs):
                    torch.cuda.synchronize();start=time.perf_counter()
                    value=old(*args,**kwargs)
                    torch.cuda.synchronize();measured[key]=(time.perf_counter()-start)*1000
                    return value
                setattr(obj,method,timed)
                return old
            encode=wrap(index.embedding,'encode_queries','query_encode_ms')
            neural=wrap(index.reranker,'score','neural_ms')
            first=wrap(router,'retrieve','retrieve_including_encode_ms')
            try:
                torch.cuda.synchronize();start=time.perf_counter()
                result=router.search(index,q['query'],allowed=allowed,policy=policy)
                torch.cuda.synchronize();total=(time.perf_counter()-start)*1000
            finally:
                index.embedding.encode_queries=encode;index.reranker.score=neural;router.retrieve=first
            measured['remaining_recall_ms']=max(0,measured.pop('retrieve_including_encode_ms')-measured['query_encode_ms'])
            measured['format_and_fuse_ms']=max(0,total-sum(measured.values()))
            measured.update(total_ms=total,query_id=q['id'],permitted=len(allowed),
                            same_ids=[r['id'] for r in result]==rows[q['id']]['new']['ids'])
            measurements.append(measured)
        assert all(r['same_ids'] for r in measurements)
        panels[kind]={'queries':measurements,'median_stages_ms':{n:statistics.median(r[n] for r in measurements) for n in ('query_encode_ms','remaining_recall_ms','neural_ms','format_and_fuse_ms','total_ms')}}
        index.close();gc.collect()
    save(LOG/'latency-profile.json',panels);print('profile', {k:v['median_stages_ms'] for k,v in panels.items()},flush=True)
if __name__=='__main__':main()
