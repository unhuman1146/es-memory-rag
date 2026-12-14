"""Paired old/new runtime comparison on identical, explicitly retired Chinese queries."""
import sys,json,hashlib,random,statistics,time
from pathlib import Path
root=Path('D:/moyuan-next-20261116');source=root/'moyuan-2.4.1'
sys.path[:0]=[str(source/'tools'),str(source/'src')]
from benchmark_experts import Experiment,read,write,sha
from benchmark_memory import measures
from evaluate_experts import check
from moyuan.adaptive_experts import AdaptiveExpertIndex,ExpertPolicy
from moyuan.cascade_retrieval import CascadeMemoryIndex,CascadePolicy
import torch,numpy as np
e=Experiment(root);config=read(e.out/'frozen-policy.json');check(e,config)
assert (e.out/'test-opened.json').exists()
for rel in ('src/moyuan/cascade_retrieval.py','src/moyuan/learned_retrieval.py','src/moyuan/adapters/qwen3.py'):
    assert sha(source/rel)==sha(root/'moyuan-2.4.0'/rel),rel
old_policy=CascadePolicy(read(root/'runs/v24/evaluation/frozen-policy.json')['cascade']);new_policy=ExpertPolicy(config['experts'])
items=sorted(e.items('regression_zh'),key=lambda r:hashlib.sha256(('latency24|'+r['id']).encode()).hexdigest())[:48]
e.embedding.encode_queries(['预热']);e.reranker.score('预热',['预热'])
records=[];gold=e.gold('regression_zh')
for n,item in enumerate(items):
    base=e.index(item['group']);allowed=[i for i,d in enumerate(base.documents) if d['metadata']['turn']<item['cutoff']]
    old=CascadeMemoryIndex.__new__(CascadeMemoryIndex);old.__dict__=dict(base.__dict__);old.cascade=old_policy
    new=AdaptiveExpertIndex.__new__(AdaptiveExpertIndex);new.__dict__=dict(base.__dict__);new.experts=new_policy
    for repeat in range(2):
        methods=['2.4.0','2.4.1'];random.Random(717+n*2+repeat).shuffle(methods)
        for method in methods:
            index=old if method=='2.4.0' else new;e.reranker.batch_size=16 if method=='2.4.0' else 32
            pairs=e.reranker.pairs_scored;torch.cuda.synchronize();started=time.perf_counter()
            result=index.search(item['query'],allowed=allowed);torch.cuda.synchronize();duration=time.perf_counter()-started
            ids=[r['id'] for r in result]
            records.append({'id':item['id'],'method':method,'repeat':repeat,'seconds':duration,'result_ids':ids,
                'metrics':measures(ids,gold[item['id']]),'pairs':e.reranker.pairs_scored-pairs})
    if (n+1)%12==0:print({'compared_chinese_queries':n+1},flush=True)
metrics={}
for method in ('2.4.0','2.4.1'):
    rows=[r for r in records if r['method']==method];durations=[r['seconds'] for r in rows]
    metrics[method]={'median_ms':statistics.median(durations)*1000,'p95_ms':float(np.quantile(durations,.95))*1000,
        'ndcg10':statistics.mean(r['metrics']['ndcg10'] for r in rows),'recall10':statistics.mean(r['metrics']['recall10'] for r in rows),
        'mean_pairs':statistics.mean(r['pairs'] for r in rows)}
report={'fresh_holdout':False,'queries':48,'repeats':2,'metrics':metrics,'records':records,
    'old_runtime_files_identical_to_2_4_0':True,'same_query_ids_as_2_4_0_latency_report':True,
    'query_cache_used':False,'model_and_index_warm':True,'model_load_and_index_build_timed':False,
    'old_batch_size':16,'new_batch_size':32,'policy_sha256':sha(e.out/'frozen-policy.json')}
write(e.out/'old-new-chinese-latency.json',report);print(metrics,flush=True)
