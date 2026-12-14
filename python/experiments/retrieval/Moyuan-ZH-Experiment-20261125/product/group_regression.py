"""Local-only domain transfer check on the earlier public GroupAssistBench holdout."""
import collections
import hashlib
import importlib.util
import statistics
import sys
import time
from bench_zh import HOME, LOG, POLICY, ROOT, metrics, read, sha, summarize, write
SPLIT=HOME/'runs/sealed';DATA=HOME/'data/groupassist/dataset'
NORMALIZE=HOME/'moyuan-2.4.3/tools/benchmark_memory.py'
def pick():
    groups=collections.defaultdict(list)
    for q in read(SPLIT/'test.queries.json'):groups[q['group']].append(q)
    return {g:sorted(rows,key=lambda q:hashlib.sha256(('zh-chat-transfer-247:'+q['id']).encode()).digest())[:6]
            for g,rows in sorted(groups.items())}
def freeze():
    source=read(SPLIT/'seal.json')
    assert sha(DATA/'contexts.json')==source['source_files']['contexts.json']
    groups=pick()
    write(LOG/'group-plan.json',{'data_revision':source['revision'],'normalizer':sha(NORMALIZE),'script':sha(ROOT/'product/group_regression.py'),
          'selected':sha(LOG/'selected.json'),'sample':{g:[q['id'] for q in qs] for g,qs in groups.items()},
          'time':time.time(),'use':'Historical public anonymized Chinese chat regression; local inference only; no raw conversations in delivery. Pair by group.'})
def run():
    import numpy as np
    import torch
    from moyuan_chinese import chinese_search
    from moyuan.adaptive_experts import AdaptiveExpertIndex,ExpertPolicy
    from moyuan.adapters.qwen3 import Qwen3Embedding,Qwen3Reranker
    plan=read(LOG/'group-plan.json');assert plan['script']==sha(ROOT/'product/group_regression.py') and plan['normalizer']==sha(NORMALIZE)
    assert plan['selected']==sha(LOG/'selected.json')
    paths=sys.path[:]
    try:
        spec=importlib.util.spec_from_file_location('public_turn_normalizer',NORMALIZE);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    finally:sys.path[:]=paths
    groups=pick();assert {g:[q['id'] for q in qs] for g,qs in groups.items()}==plan['sample']
    torch.set_num_threads(4)
    enc=Qwen3Embedding(HOME/'models/Qwen3-Embedding-0.6B',device='cuda',cache_entries=0,batch_size=32)
    ranker=Qwen3Reranker(HOME/'models/Qwen3-Reranker-0.6B',device='cuda',batch_size=32)
    cfg=read(POLICY);expert=ExpertPolicy(cfg['experts']);params={k:v for k,v in cfg['parameters'].items() if k in ('rrf_k','dense_weight','candidate_limit')}
    records=[];context=read(DATA/'contexts.json');preset=read(LOG/'selected.json')['preset']
    for group,qs in groups.items():
        docs=module.citation_documents(group,context[group]);ordered=sorted(range(len(docs)),key=lambda i:(len(docs[i]['text']),i))
        vectors=np.empty((len(docs),1024),dtype=np.float32)
        for j in range(0,len(docs),256):
            chunk=ordered[j:j+256];vectors[chunk]=enc.encode_documents([docs[i]['text'] for i in chunk])
        index=AdaptiveExpertIndex(docs,enc,ranker,vectors=vectors,experts=expert,**params)
        for n,q in enumerate(qs):
            r={'id':q['id'],'group':group};allowed=[i for i,d in enumerate(docs) if d['metadata']['turn']<q['cutoff']]
            permitted={docs[i]['id'] for i in allowed};arms=['fixed16','dynamic','candidate'];off=n%3
            for a in arms[off:]+arms[:off]:
                before=ranker.pairs_scored;torch.cuda.synchronize();start=time.perf_counter()
                if a=='candidate':items=chinese_search(index,q['query'],allowed=allowed,preset=preset)
                else:items=index.search(q['query'],limit=10,allowed=allowed,route='probe16' if a=='fixed16' else None)
                torch.cuda.synchronize();ids=[d['id'] for d in items];assert set(ids)<=permitted
                r[a]={'ids':ids,'ms':1000*(time.perf_counter()-start),'pairs':ranker.pairs_scored-before,'route':index.last_trace['selected']}
            records.append(r)
        index.close();del index,vectors
        print('real-chat group',len(records),flush=True)
    write(LOG/'group-rankings.json',records)
    goldfile=SPLIT/'test.gold.json';assert sha(goldfile)==read(SPLIT/'seal.json')['split_files'][goldfile.name]
    gold=read(goldfile);dense=summarize(records,gold,['fixed16','dynamic','candidate']);diffs={}
    for other in ('fixed16','dynamic'):
        means=[statistics.mean(metrics(r['candidate']['ids'],gold[r['id']])[0]-metrics(r[other]['ids'],gold[r['id']])[0]
            for r in records if r['group']==g) for g in groups]
        ci=np.quantile(np.random.default_rng(2474).choice(means,(10000,len(means))).mean(axis=1),[.025,.975])
        diffs[other]={'delta':dense['candidate']['ndcg']-dense[other]['ndcg'],'ci95':ci.tolist()}
    write(LOG/'group-result.json',{'n':len(records),'groups':len(groups),'measures':dense,'candidate_differences':diffs,
                                   'rankings':sha(LOG/'group-rankings.json'),'historical_regression':True,'local_only':True})
if __name__=='__main__':{'freeze':freeze,'run':run}[sys.argv[1]]()

