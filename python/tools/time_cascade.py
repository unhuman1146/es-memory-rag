"""Balanced warm-model timings, cold query embeddings, on sealed query IDs."""
import argparse
import copy
import hashlib
import random
import statistics
import time
from pathlib import Path

from benchmark_cascade import Experiment,read,write,source_check
from benchmark_memory import measures
from moyuan.cascade_retrieval import CascadePolicy
from moyuan.learned_retrieval import LearnedMemoryIndex,UtilityRouter


def main():
    import numpy as np
    import torch
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);args=p.parse_args()
    experiment=Experiment(args.root);out=experiment.out
    if not (out/'test_cn-report.json').exists():raise ValueError('finish frozen quality evaluation first')
    config=read(out/'frozen-policy.json');source_check(experiment,config)
    policy=CascadePolicy(config['cascade']);fixed_budget=int(config['best_fixed_cascade'].replace('cascade',''))
    items=sorted(read(experiment.seal/'test_cn.queries.json'),key=lambda x:hashlib.sha256(('latency24|'+x['id']).encode()).hexdigest())[:48]
    predictions={r['id']:r for r in read(out/'test_cn-predictions.json')}
    experiment.embedding.encode_queries(['模型预热'])
    experiment.reranker.score('模型预热',['模型预热文本'])
    methods=['hybrid','fixed32','best_fixed_cascade','routed'];records=[];mismatches=[]
    torch.cuda.reset_peak_memory_stats()
    for n,item in enumerate(items):
        index=experiment.index(item['group']);index.cascade=policy;allowed=experiment.allowed(index,item)
        baseline=LearnedMemoryIndex.__new__(LearnedMemoryIndex);baseline.__dict__=dict(index.__dict__);baseline.router=UtilityRouter()
        # All methods use exactly the same weights, corpus, kernels and query cache setting.
        for repeat in range(2):
            order=methods[:];random.Random(20261116+n*2+repeat).shuffle(order)
            for method in order:
                pairs=experiment.reranker.pairs_scored;torch.cuda.synchronize();start=time.perf_counter()
                if method in ('hybrid','fixed32'):
                    result=baseline.search(item['query'],allowed=allowed,route='hybrid' if method=='hybrid' else 'rerank')
                else:
                    result=index.search(item['query'],allowed=allowed,route=fixed_budget if method=='best_fixed_cascade' else None)
                torch.cuda.synchronize();seconds=time.perf_counter()-start
                expected=predictions[item['id']]['rankings'][config['best_fixed_cascade'] if method=='best_fixed_cascade' else method][:10]
                ids=[r['id'] for r in result]
                if ids!=expected:mismatches.append({'query_id':item['id'],'method':method,'repeat':repeat,'expected':expected,'actual':ids})
                records.append({'query_id':item['id'],'method':method,'repeat':repeat,'seconds':seconds,
                    'pairs':experiment.reranker.pairs_scored-pairs,'documents':len(allowed),'result_ids':ids})
        if (n+1)%8==0:print({'timed_queries':n+1},flush=True)
    metrics={m:{'median_seconds':statistics.median(r['seconds'] for r in records if r['method']==m),
        'p95_seconds':float(np.quantile([r['seconds'] for r in records if r['method']==m],.95)),
        'mean_pairs':statistics.mean(r['pairs'] for r in records if r['method']==m)} for m in methods}
    median_ratio=metrics['routed']['median_seconds']/metrics['fixed32']['median_seconds']
    p95_ratio=metrics['routed']['p95_seconds']/metrics['fixed32']['p95_seconds']
    gold=read(experiment.seal/'test_cn.gold.json')
    online_metrics={}
    for method in methods:
        values=[measures(r['result_ids'],gold[r['query_id']]) for r in records if r['method']==method]
        online_metrics[method]={k:sum(v[k] for v in values)/len(values) for k in ('ndcg10','recall10','mrr10','hit10')}
    report={'queries':len(items),'repeats':2,'methods':metrics,'median_ratio':median_ratio,'p95_ratio':p95_ratio,
        'latency_gate_passed':median_ratio<=.8 and p95_ratio<=1.1,
        'joint_primary_gate_passed':read(out/'test_cn-report.json')['quality_gate_passed'] and median_ratio<=.8 and p95_ratio<=1.1,
        'frozen_policy_sha256':hashlib.sha256((out/'frozen-policy.json').read_bytes()).hexdigest(),
        'query_encoding_included':True,'query_vector_cache_used':False,'corpus_indexing_and_model_load_included':False,
        'method_order':'deterministic randomized balanced two repeats per query',
        'hardware':torch.cuda.get_device_name(),'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(),
        'online_metrics_same_48_queries':online_metrics,
        'online_vs_batched_top10_mismatches':mismatches,'records':records}
    write(out/'latency-report.json',report)
    print({k:v for k,v in report.items() if k not in ('records','online_vs_batched_top10_mismatches')},flush=True)
    print({'online_vs_batched_top10_mismatches':len(mismatches)},flush=True)


if __name__=='__main__':main()
