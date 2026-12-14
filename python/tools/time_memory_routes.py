"""Measure warm real-model query latency after the one-shot quality evaluation."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time

from benchmark_memory import Experiment,read,write,source_check

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('data','seal','models','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--device',default='cuda')
    args=parser.parse_args()
    if not (args.output/'test-report.json').exists():raise ValueError('quality evaluation must finish first')
    experiment=Experiment(args)
    freeze=read(args.output/'frozen-policy.json');source_check(experiment,freeze)
    from moyuan.learned_retrieval import UtilityRouter
    import numpy as np
    import torch
    items=sorted(read(args.seal/'test.queries.json'),key=lambda x:hashlib.sha256(('timing|'+x['id']).encode()).hexdigest())[:24]
    # Load both models and warm kernels before timings; no query-vector cache.
    experiment.embedding.encode_queries(['模型预热'])
    experiment.reranker.score('模型预热',['模型预热文本'])
    records=[]
    if args.device.startswith('cuda'):torch.cuda.reset_peak_memory_stats()
    for item in items:
        index,allowed,recent=experiment.inputs(item)
        index.rrf_k=freeze['parameters']['rrf_k'];index.dense_weight=freeze['parameters']['dense_weight']
        index.candidate_limit=freeze['parameters']['candidate_limit'];index.router=UtilityRouter(freeze['policy'])
        for method in ('hybrid','rerank','context','routed'):
            pairs=experiment.reranker.pairs_scored
            start=time.perf_counter()
            # Ordinary baselines do not pay for context-query encoding.
            result=index.search(item['query'],allowed=allowed,recent=recent if method in ('context','routed') else [],
                contexts=experiment.doc_contexts[item['group']],route=None if method=='routed' else method)
            duration=time.perf_counter()-start
            records.append({'method':method,'seconds':duration,'corpus_documents':len(allowed),
                'reranker_pairs':experiment.reranker.pairs_scored-pairs,'results':len(result)})
    report={'queries':len(items),'model_load_and_document_indexing_included':False,
        'query_encoding_bm25_fusion_and_selected_reranking_included':True,
        'query_vector_cache_used':False,'hardware':torch.cuda.get_device_name() if args.device.startswith('cuda') else 'CPU',
        'methods':{method:{'median_seconds':statistics.median(x['seconds'] for x in records if x['method']==method),
            'p95_seconds':float(np.quantile([x['seconds'] for x in records if x['method']==method],.95)),
            'mean_reranker_pairs':statistics.mean(x['reranker_pairs'] for x in records if x['method']==method)}
            for method in ('hybrid','rerank','context','routed')},
        'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated() if args.device.startswith('cuda') else None,
        'corpus_documents_range':[min(x['corpus_documents'] for x in records),max(x['corpus_documents'] for x in records)],
        'policy_sha256':hashlib.sha256((args.output/'frozen-policy.json').read_bytes()).hexdigest(),
        'limitations':['single machine, 24 deterministic held-out queries, warm models',
                       'measurement replays fixed routes after quality test; no hyperparameter changes'],
        'measurements':records}
    write(args.output/'latency-report.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='measurements'},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
