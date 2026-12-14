"""Prospectively specified ablations. Their quality uses the primary blind population."""
import collections
import math
import statistics
import sys
import time
from bench_zh import HOME, LOG, POLICY, ROOT, SEAL, read, sha, write, metrics
from moyuan_chinese import candidates, query_parts
def freeze():
    assert not (LOG/'opened.json').exists()
    write(LOG/'ablation-plan.json',{'utc':time.time(),'script':sha(ROOT/'product/compare_hybrid.py'),'primary':sha(LOG/'protocol.json'),
          'selection':sha(LOG/'selected.json'),'arms':['ordinary','clean_single'],
          'ordinary':'2.4.7 LearnedMemoryIndex.retrieve, original query, plain BM25+dense top10',
          'clean_single':'strip query clock and run candidate lexical/dense ranking without date lane or list decomposition',
          'timing':'supplemental accuracy only, register before opening primary blind qrels; no latency comparison across runs'})
def evaluate():
    import numpy as np
    import torch
    from moyuan.adapters.qwen3 import Qwen3Embedding
    from moyuan.learned_retrieval import LearnedMemoryIndex
    plan=read(LOG/'ablation-plan.json');assert plan['script']==sha(ROOT/'product/compare_hybrid.py')
    assert plan['utc']<read(LOG/'opened.json')['time']
    p=read(LOG/'protocol.json');corpus=read(SEAL/'corpora.json');queries={q['id']:q for q in read(SEAL/'test_zh.queries.json')}
    groups=collections.defaultdict(list)
    for qid in p['sample']['zh']:groups[queries[qid]['group']].append(queries[qid])
    params={k:v for k,v in read(POLICY)['parameters'].items() if k in ('rrf_k','dense_weight','candidate_limit')}
    torch.set_num_threads(4);encoder=Qwen3Embedding(HOME/'models/Qwen3-Embedding-0.6B',device='cuda',batch_size=32,cache_entries=0)
    output=[]
    for group,qs in sorted(groups.items()):
        docs=corpus[group];ordered=sorted(range(len(docs)),key=lambda i:(len(docs[i]['text']),i))
        vec=np.empty((len(docs),1024),dtype=np.float32)
        for j in range(0,len(docs),256):
            chunk=ordered[j:j+256];vec[chunk]=encoder.encode_documents([docs[i]['text'] for i in chunk])
        index=LearnedMemoryIndex(docs,encoder,None,vectors=vec,**params)
        for q in qs:
            allowed=[i for i,d in enumerate(docs) if d['metadata']['turn']<q['cutoff'] and d['metadata'].get('owner',group)==group]
            text,times,parts=query_parts(q['query'])
            vectors=encoder.encode_queries([q['query'],text])
            raw=index.retrieve(q['query'],allowed=allowed,query_vector=vectors[0],include_context=False)['plain'][:10]
            plain,_=candidates(index,text,vectors[1],allowed,set())
            output.append({'id':q['id'],'cluster':q['cluster'],'explicit_time':bool(times),'list_query':len(parts)>=2,
                           'ordinary':[docs[i]['id'] for i in raw],'clean_single':[docs[i]['id'] for i in plain[:10]]})
        index.close();del vec,index
        print('ablation',group,flush=True)
    write(LOG/'ablation-rankings.json',output)
    gold=read(SEAL/'test_zh.gold.json');candidate={r['id']:r['candidate']['ids'] for f in LOG.glob('blind-*.json') for r in read(f)}
    summary={}
    for arm in ('ordinary','clean_single'):
        stats=[metrics(r[arm],gold[r['id']]) for r in output]
        diff=[metrics(candidate[r['id']],gold[r['id']])[0]-x for r,(x,_) in zip(output,stats)]
        cl={r['cluster'] for r in output};means=[statistics.mean(d for r,d in zip(output,diff) if r['cluster']==c) for c in sorted(cl)]
        ci=np.quantile(np.random.default_rng(2473).choice(means,(10000,len(means))).mean(axis=1),[.025,.975])
        summary[arm]={'ndcg':statistics.mean(x for x,y in stats),'recall':statistics.mean(y for x,y in stats),
                      'candidate_minus_baseline':statistics.mean(diff),'ci95':ci.tolist()}
    write(LOG/'ablation.json',{'n':len(output),'rankings_sha256':sha(LOG/'ablation-rankings.json'),'results':summary})
if __name__=='__main__':
    {'freeze':freeze,'evaluate':evaluate}[sys.argv[1]]()

