"""Chinese development selection and question-disjoint blind comparison. Large arrays stay in RAM."""
import hashlib
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path
from collections import Counter, defaultdict
ROOT=Path(__file__).resolve().parent.parent
PREVIOUS=Path(os.getenv('MOYUAN_KAG_PRODUCT',str(ROOT.parent/'Moyuan-KAG-Experiment-20261125'/'product')))
sys.path.insert(0,str(PREVIOUS))
from experiment_common import BASE, HOME, POLICY, SEAL, read, sha, write
sys.path.insert(0,str(ROOT/'product'))
LOG=ROOT/'logs';TMP=ROOT/'scratch'
def env():
    import tempfile
    for key in ('TEMP','TMP','TMPDIR','HF_HOME','TORCH_HOME','TRITON_CACHE_DIR','CUDA_CACHE_PATH','MPLCONFIGDIR','XDG_CACHE_HOME','NUMBA_CACHE_DIR'):
        path=TMP/key;path.mkdir(parents=True,exist_ok=True);os.environ[key]=str(path)
    tempfile.tempdir=str(TMP/'TEMP')
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false')
env()
from moyuan_chinese import PRESETS,chinese_search
ARMS=['fixed16','dynamic','candidate']
def choose(split,lang,size,excluded):
    grouped=defaultdict(list)
    for q in read(SEAL/f'{split}_{lang}.queries.json'):
        if q['pair_id'] not in excluded:grouped[q['group']].append(q)
    selected=[]
    for group,rows in sorted(grouped.items()):
        ordered=sorted(rows,key=lambda q:hashlib.sha256(('zh-first-20261125-v1:'+q['pair_id']).encode()).digest())
        selected.extend(ordered[:size])
    return selected
def setup():
    manifest=read(SEAL/'seal.json')
    for n in ('corpora.json','dev_zh.queries.json','test_zh.queries.json','test_en.queries.json'):
        assert sha(SEAL/n)==manifest['files'][n]
    previous=read(PREVIOUS.parent/'logs/freeze.json')
    oldids={qid for lst in previous['sample_ids'].values() for qid in lst}
    excl={q['pair_id'] for q in read(SEAL/'test_zh.queries.json') if q['id'] in oldids}
    dev=choose('dev','zh',32,set());test=choose('test','zh',20,excl);en=choose('test','en',2,excl)
    assert len(dev)==64 and len(test)==160 and len(en)==16 and not set(q['pair_id'] for q in test)&excl
    assert not {q['cluster'] for q in dev}&{q['cluster'] for q in test}
    write(LOG/'protocol.json',{'sample':{k:[q['id'] for q in v] for k,v in [('dev',dev),('zh',test),('en',en)]},
        'corpus_revision':manifest['revision'],'corpus_seal':sha(SEAL/'seal.json'),'previous_opened_pairs_excluded':len(excl),
        'models':{k:sha(HOME/'models'/k/'asset-manifest.json') for k in ['Qwen3-Embedding-0.6B','Qwen3-Reranker-0.6B']},
        'inputs':{p.name:sha(p) for p in (ROOT/'product').glob('*.py')},'old_policy':sha(POLICY),
        'selection':'highest dev nDCG among presets within 0.01 of best dev Recall, 0.005 nDCG near-tie goes to lowest P95',
        'primary':'Chinese paired persona-bootstrap 95% lower bound of nDCG gain vs fixed16 >0 and Recall no more than 0.01 lower. Chinese median <=80 ms and p95<=250ms. English host top10 exactly preserved.',
        'timing':'warm per query, one latency per arm, cyclic randomized order, no query cache, live GPU synchronization; excludes indexing and generation',
        'split':'same eight test personas as prior round, all prior test pair IDs excluded; two separate development personas. English is a regression sentinel.'})
    return dev,test,en
def metrics(ids,gold):
    import math
    want=set(gold);dcg=sum(1/math.log2(j+2) for j,x in enumerate(ids[:10]) if x in want)
    return dcg/sum(1/math.log2(j+2) for j in range(min(10,len(want)))),len(want&set(ids[:10]))/len(want)
def summarize(records,gold,arms):
    import numpy as np
    result={}
    for a in arms:
        scores=[metrics(r[a]['ids'],gold[r['id']]) for r in records];times=[r[a]['ms'] for r in records]
        result[a]={'ndcg':statistics.mean(x for x,y in scores),'recall':statistics.mean(y for x,y in scores),
                   'p50':statistics.median(times),'p95':float(np.quantile(times,.95)),
                   'pairs':statistics.mean(r[a]['pairs'] for r in records),'routes':dict(Counter(r[a]['route'] for r in records))}
    return result
def run():
    import gc
    import numpy as np
    import torch
    from moyuan.adaptive_experts import AdaptiveExpertIndex,ExpertPolicy
    from moyuan.adapters.qwen3 import Qwen3Embedding,Qwen3Reranker
    from moyuan_chinese import chinese
    torch.set_num_threads(4)
    dev,test,en=setup()
    config=read(POLICY);policy=ExpertPolicy(config['experts'])
    params={k:v for k,v in config['parameters'].items() if k in ('rrf_k','dense_weight','candidate_limit')}
    embedding=Qwen3Embedding(HOME/'models/Qwen3-Embedding-0.6B',device='cuda',batch_size=32,cache_entries=0)
    reranker=Qwen3Reranker(HOME/'models/Qwen3-Reranker-0.6B',device='cuda',batch_size=32)
    embedding.encode_queries(['热身']);reranker.score('热身',['热身'])
    docs=read(SEAL/'corpora.json')
    def phase(name,items,arms,winner=None):
        groups=defaultdict(list);records=[]
        for q in items:groups[q['group']].append(q)
        for group,qs in sorted(groups.items()):
            rows=docs[group];order=sorted(range(len(rows)),key=lambda i:(len(rows[i]['text']),i))
            matrix=np.empty((len(rows),1024),dtype=np.float32)
            for at in range(0,len(order),256):
                idx=order[at:at+256];matrix[idx]=embedding.encode_documents([rows[i]['text'] for i in idx])
            index=AdaptiveExpertIndex(rows,embedding,reranker,vectors=matrix,experts=policy,**params)
            for i in range(len(rows)):index.rerank_text(i,'')
            # Dates are cached on first use within the authorized subset. Query timings include that work.
            for j,q in enumerate(qs):
                rec={'id':q['id'],'cluster':q['cluster'],'group':group}
                allowed=[i for i,d in enumerate(rows) if d['metadata']['turn']<q['cutoff'] and d['metadata'].get('owner',group)==group]
                valid={rows[i]['id'] for i in allowed}
                choices=list(arms);random.Random(20261125+j//len(arms)).shuffle(choices);rot=j%len(arms);choices=choices[rot:]+choices[:rot]
                for arm in choices:
                    before=reranker.pairs_scored;torch.cuda.synchronize();start=time.perf_counter()
                    if arm=='fixed16' or arm=='dynamic' or (arm=='candidate' and not chinese(q['query'])):
                        out=index.search(q['query'],limit=10,allowed=allowed,route='probe16' if arm=='fixed16' else None)
                    else:out=chinese_search(index,q['query'],limit=10,allowed=allowed,preset=winner if arm=='candidate' else arm)
                    torch.cuda.synchronize();ms=(time.perf_counter()-start)*1000
                    ids=[d['id'] for d in out];assert len(ids)==len(set(ids))<=10 and set(ids)<=valid
                    rec[arm]={'ids':ids,'route':index.last_trace['selected'],'ms':ms,'pairs':reranker.pairs_scored-before}
                records.append(rec)
            write(LOG/(name+'-'+group+'.json'),records[-len(qs):]);print(name,group,len(qs),flush=True)
            index.close();del matrix,index;gc.collect()
        return records
    development=phase('dev',dev,['fixed16',*PRESETS])
    manifest=read(SEAL/'seal.json')['files']
    devpath=SEAL/'dev_zh.gold.json';assert sha(devpath)==manifest[devpath.name]
    dev_stats=summarize(development,read(devpath),['fixed16',*PRESETS])
    bestrecall=max(dev_stats[k]['recall'] for k in PRESETS)
    valid=[k for k in PRESETS if dev_stats[k]['recall']>=bestrecall-.01]
    best=max(dev_stats[k]['ndcg'] for k in valid)
    winner=min((k for k in valid if dev_stats[k]['ndcg']>=best-.005),key=lambda k:dev_stats[k]['p95'])
    write(LOG/'selected.json',{'preset':winner,'development':dev_stats,'protocol':sha(LOG/'protocol.json'),'time':time.time()})
    print('selected',winner,flush=True)
    primary=phase('blind',test,ARMS,winner)
    english=phase('regression',en,['dynamic','candidate'],winner)
    optional=['protocol.json','selected.json']
    commit={p.name:sha(p) for p in LOG.glob('*.json') if p.name.startswith(('blind-','regression-')) or p.name in optional}
    write(LOG/'committed.json',{'files':commit,'time':time.time()})
    assert len(primary)==160 and len(english)==16
    path=SEAL/'test_zh.gold.json';assert sha(path)==manifest[path.name]
    write(LOG/'opened.json',{'commit':sha(LOG/'committed.json'),'time':time.time()})
    gold=read(path);stats=summarize(primary,gold,ARMS)
    clusters=sorted({r['cluster'] for r in primary})
    delta=[statistics.mean(metrics(r['candidate']['ids'],gold[r['id']])[0]-metrics(r['fixed16']['ids'],gold[r['id']])[0] for r in primary if r['cluster']==c) for c in clusters]
    ci=np.quantile(np.random.default_rng(2472).choice(delta,(10000,len(delta))).mean(axis=1),[.025,.975]).tolist()
    same=sum(r['candidate']['ids']==r['dynamic']['ids'] for r in english)
    candidate=stats['candidate']
    write(LOG/'result.json',{'selected':winner,'zh':stats,'delta_vs_fixed16':statistics.mean(delta),'ci95':ci,
        'english_top10_equal':[same,len(english)],'gate':{'ndcg':ci[0]>0,'recall':candidate['recall']>=stats['fixed16']['recall']-.01,
        'median':candidate['p50']<=80,'p95':candidate['p95']<=250,'english':same==len(english)}})
    print('complete',flush=True)
if __name__=='__main__':run()

