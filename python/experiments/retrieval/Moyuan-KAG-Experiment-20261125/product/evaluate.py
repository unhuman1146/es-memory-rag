"""Write predictions before opening qrels. Named arms all run their own online search."""
import copy
import gc
import hashlib
import json
import random
import statistics
import time
from experiment_common import HOME,LOG,ROOT,SEAL,TMP,POLICY,environment,read,sample,sha,write
environment()
import numpy as np
import torch
from moyuan.adaptive_experts import AdaptiveExpertIndex, ExpertPolicy
from moyuan.adapters.qwen3 import Qwen3Embedding,Qwen3Reranker
from moyuan_kag_learned import EnglishBudgetPolicy,project_from_query,evidence_chain

def check():
    protocol=read(LOG/'freeze.json')
    for file,digest in protocol['inputs'].items():
        assert sha(ROOT/'product'/file)==digest,file
    assert sha(POLICY)==protocol['policy'] and sha(SEAL/'seal.json')==protocol['corpus_seal']
    return protocol
def predict():
    protocol=check()
    assert not (LOG/'opened.json').exists()
    torch.set_num_threads(4)
    embedding=Qwen3Embedding(HOME/'models/Qwen3-Embedding-0.6B',device='cuda',batch_size=32,cache_entries=0)
    reranker=Qwen3Reranker(HOME/'models/Qwen3-Reranker-0.6B',device='cuda',batch_size=32)
    embedding.encode_queries(['warmup']);reranker.score('warmup',['warmup'])
    cfg=read(POLICY); expert=ExpertPolicy(cfg['experts'])
    capped=copy.copy(expert);capped.__class__=EnglishBudgetPolicy
    params={k:v for k,v in cfg['parameters'].items() if k in ('rrf_k','dense_weight','candidate_limit')}
    groups=read(SEAL/'corpora.json');items=sample()
    groups.update(read(TMP/'challenge-docs.json'));items.update(read(TMP/'challenge-queries.json'))
    hashes={}
    for group,qs in sorted(items.items()):
        rows=groups[group];synthetic=group.startswith('challenge-')
        for d in rows:
            d['metadata'].setdefault('source_ids',[d['id']])
        vec=embedding.encode_documents([d['text'] for d in rows]) if synthetic else np.load(TMP/(group+'.npy'),allow_pickle=False)
        if not synthetic:assert sha(TMP/(group+'.npy'))==read(LOG/'embeddings.json')[group]['vector_sha256']
        index=AdaptiveExpertIndex(rows,embedding,reranker,vectors=vec,experts=expert,**params)
        for i,d in enumerate(rows):index.rerank_text(i,'')
        records=[]
        for n,q in enumerate(qs):
            allowed=[i for i,d in enumerate(rows) if d['metadata']['turn'] < q['cutoff'] and d['metadata'].get('owner',group)==group]
            valid={rows[i]['id'] for i in allowed}
            order=list(protocol['arms'])
            random.Random(n//4+20261125).shuffle(order)
            r=n%4;order=order[r:]+order[:r]
            methods={}
            for arm in order:
                index.experts=capped if arm=='kag_cap' else expert
                torch.cuda.synchronize();start=time.perf_counter();before=reranker.pairs_scored
                target=project_from_query(q['query']) if arm.startswith('kag') else None
                if target:
                    result=evidence_chain(target,(rows[i] for i in allowed)) if len(allowed)<3000 else []
                    trace='proof' if result else 'abstain'
                else:
                    result=index.search(q['query'],limit=10,allowed=allowed,route='probe16' if arm=='fixed16' else None)
                    trace=index.last_trace['selected']
                torch.cuda.synchronize();elapsed=1000*(time.perf_counter()-start);ids=[d['id'] for d in result]
                assert len(ids)==len(set(ids)) and set(ids)<=valid and len(ids)<=10
                methods[arm]={'ids':ids,'ms':elapsed,'pairs':reranker.pairs_scored-before,'route':trace}
            records.append({'id':q['id'],'cluster':q['cluster'],'language':q['language'],'group':group,'arms':methods})
        p=LOG/(group+'-ranks.json');write(p,records);hashes[p.name]=sha(p)
        print(group,len(records),flush=True)
        index.close();del index,vec;gc.collect()
    write(LOG/'predictions-committed.json',{'hashes':hashes,'freeze':sha(LOG/'freeze.json'),'utc':time.time()})
    embedding.close();reranker.close()

def metrics(ids,gold):
    import math
    g=set(gold);hits=[1/math.log2(i+2) for i,s in enumerate(ids[:10]) if s in g]
    return {'ndcg':sum(hits)/sum(1/math.log2(i+2) for i in range(min(10,len(g)))),'recall':len(set(ids[:10])&g)/len(g)}
def score():
    p=check();commit=read(LOG/'predictions-committed.json');assert commit['freeze']==sha(LOG/'freeze.json')
    records=[]
    for key,h in commit['hashes'].items():
        assert sha(LOG/key)==h
        records.extend(read(LOG/key))
    ids={r['id'] for r in records};assert len(ids)==len(records)==496
    expected={i for rows in p['sample_ids'].values() for i in rows}
    assert {r['id'] for r in records if r['group'].startswith('lifebench')}==expected
    write(LOG/'opened.json',{'utc':time.time(),'commit':sha(LOG/'predictions-committed.json')})
    gold={}
    for lang in ('zh','en'):
        path=SEAL/f'test_{lang}.gold.json'
        assert sha(path)==read(SEAL/'seal.json')['files'][path.name]
        gold.update(read(path))
    diag=read(TMP/'challenge-gold.json');out={}
    rng=np.random.default_rng(1729)
    for lang in ('zh','en'):
        rows=[r for r in records if r['language']==lang and r['id'] in expected]
        out[lang]={'queries':len(rows),'arms':{},'comparisons':{},'gates':{}}
        for arm in p['arms']:
            m=[metrics(r['arms'][arm]['ids'],gold[r['id']]) for r in rows]
            t=[r['arms'][arm]['ms'] for r in rows]
            out[lang]['arms'][arm]={'ndcg':statistics.mean(v['ndcg'] for v in m),'recall':statistics.mean(v['recall'] for v in m),
                'p50_ms':statistics.median(t),'p95_ms':float(np.quantile(t,.95)),'max_ms':max(t),
                'mean_pairs':statistics.mean(r['arms'][arm]['pairs'] for r in rows),
                'proofs':sum(r['arms'][arm]['route']=='proof' for r in rows)}
        for arm in ('kag','kag_cap','dynamic'):
            for base in ('fixed16','dynamic'):
                if arm==base:continue
                diff=[metrics(r['arms'][arm]['ids'],gold[r['id']])['ndcg']-metrics(r['arms'][base]['ids'],gold[r['id']])['ndcg'] for r in rows]
                means=[statistics.mean(v for r,v in zip(rows,diff) if r['cluster']==cluster) for cluster in sorted({r['cluster'] for r in rows})]
                ci=np.quantile(rng.choice(means,(10000,len(means))).mean(axis=1),[.025,.975])
                out[lang]['comparisons'][arm+'-'+base]=dict(delta=statistics.mean(diff),ci95=ci.tolist())
        for arm in ('kag','kag_cap'):
            m=out[lang]['arms'][arm];base=out[lang]['arms']['dynamic'];d=out[lang]['comparisons'][arm+'-fixed16']
            out[lang]['gates'][arm]={'better_fixed16':d['delta']>0 and d['ci95'][0]>0,'preservation':m['ndcg']-base['ndcg']>=-.005 and m['recall']-base['recall']>=-.01,
                'latency':m['p95_ms']<=.8*base['p95_ms'] if lang=='en' else m['p50_ms']<=80 and m['p95_ms']<=250}
    out['diagnostic']={}
    for kind in sorted({v['kind'] for v in diag.values()}):
        rows=[r for r in records if r['id'] in diag and diag[r['id']]['kind']==kind]
        out['diagnostic'][kind]={'n':len(rows)}
        for arm in p['arms']:
            def complete(r,k):
                e=set(diag[r['id']]['evidence'])
                return bool(e) and e<=set(r['arms'][arm]['ids'][:k])
            out['diagnostic'][kind][arm]={'full_at2':sum(complete(r,2) for r in rows),'full_at10':sum(complete(r,10) for r in rows),
                'proofs':sum(r['arms'][arm]['route']=='proof' for r in rows),'empty':sum(not r['arms'][arm]['ids'] for r in rows)}
    write(LOG/'retrieval-results.json',out)
if __name__=='__main__':
    import sys
    (predict if sys.argv[1]=='predict' else score)()

