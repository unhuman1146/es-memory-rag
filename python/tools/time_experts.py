"""Paired online timings with cold query embeddings and warmed models/indices."""
import argparse,hashlib,random,statistics,time
from pathlib import Path
from benchmark_experts import Experiment,read,write,sha
from benchmark_memory import measures
from moyuan.adaptive_experts import AdaptiveExpertIndex,ExpertPolicy

def fixed_search(index,query,allowed,method):
    # Baseline does not pay for student or router evaluation.
    selected=index.retrieve(query,allowed=allowed,include_context=False)['plain'][:32]
    if method=='fixed32':
        scores=index.reranker.score(query,[index.rerank_text(i,query) for i in selected])
        selected=[i for i,_ in sorted(zip(selected,scores),key=lambda v:(-v[1],v[0]))]
    return [index.documents[i]['id'] for i in selected[:10]]

def main():
    import numpy as np
    import torch
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--phase',choices=['dev','test'],default='dev');p.add_argument('--queries',type=int,default=24);a=p.parse_args()
    e=Experiment(a.root);policy_path=e.out/('frozen-policy.json' if a.phase=='test' else 'expert-candidate-policy.json')
    policy_digest=sha(policy_path);config=read(policy_path);policy=ExpertPolicy(config['experts']);e.reranker.batch_size=32
    if a.phase=='test':
        from evaluate_experts import check
        check(e,config)
        if not (e.out/'test-opened.json').exists():raise ValueError('complete quality test first')
    e.embedding.encode_queries(['模型预热']);e.reranker.score('warmup',['warmup document'])
    methods=('student','calibrated','fixed32','routed');records=[];mismatches=[];gold={}
    torch.cuda.reset_peak_memory_stats()
    for lang in ('zh','en'):
        split=('test_' if a.phase=='test' else 'dev_')+lang
        items=sorted(e.items(split),key=lambda q:hashlib.sha256(('latency241|'+q['id']).encode()).hexdigest())[:a.queries]
        expected={r['id']:r for r in read(e.out/(split+'-predictions.json'))} if a.phase=='test' else {}
        gold.update(e.gold(split))
        for n,item in enumerate(items):
            original=e.index(item['group'])
            index=AdaptiveExpertIndex.__new__(AdaptiveExpertIndex);index.__dict__=dict(original.__dict__);index.experts=policy
            allowed=[i for i,d in enumerate(index.documents) if d['metadata']['turn']<item['cutoff']]
            # Build lexical windows as part of index warmup. No query results or embeddings cached.
            for i in allowed:index.rerank_text(i,'')
            for repeat in range(2):
                order=list(methods);random.Random(20261117+n*2+repeat).shuffle(order)
                for method in order:
                    count=e.reranker.pairs_scored;torch.cuda.synchronize();start=time.perf_counter()
                    if method=='fixed32':ids=fixed_search(index,item['query'],allowed,method);trace={}
                    else:
                        ids=[r['id'] for r in index.search(item['query'],allowed=allowed,route=None if method=='routed' else method)]
                        trace=dict(index.last_trace)
                    torch.cuda.synchronize();duration=time.perf_counter()-start
                    if expected and ids!=expected[item['id']]['rankings'][method]:
                        mismatches.append({'id':item['id'],'method':method,'repeat':repeat,'actual':ids,'expected':expected[item['id']]['rankings'][method]})
                    records.append({'id':item['id'],'language':lang,'method':method,'repeat':repeat,'seconds':duration,
                        'pairs':e.reranker.pairs_scored-count,'result_ids':ids,'trace':trace})
            if (n+1)%8==0:print({'language':lang,'timed':n+1},flush=True)
    metrics={};quality={}
    for lang in ('zh','en'):
        metrics[lang]={};quality[lang]={}
        for method in methods:
            rows=[r for r in records if r['language']==lang and r['method']==method];seconds=[r['seconds'] for r in rows]
            metrics[lang][method]={'median_ms':statistics.median(seconds)*1000,'p95_ms':float(np.quantile(seconds,.95))*1000,
                'mean_neural_pairs':statistics.mean(r['pairs'] for r in rows)}
            values=[measures(r['result_ids'],gold[r['id']]) for r in rows]
            quality[lang][method]={k:statistics.mean(v[k] for v in values) for k in values[0]}
    checks={'chinese_median':metrics['zh']['routed']['median_ms']<=80,'chinese_p95':metrics['zh']['routed']['p95_ms']<=250,
        'english_median_ratio':metrics['en']['routed']['median_ms']/metrics['en']['fixed32']['median_ms']<=.8,
        'english_p95_ratio':metrics['en']['routed']['p95_ms']/metrics['en']['fixed32']['p95_ms']<=1.1}
    report={'phase':a.phase,'queries_per_language':a.queries,'repeats':2,'metrics':metrics,'online_quality_subset':quality,
        'latency_checks':checks,'latency_gate_passed':all(checks.values()),'policy_sha256':policy_digest,
        'query_encoding_included':True,'query_result_or_vector_cache_used':False,'model_load_index_build_window_tokenization_included':False,
        'method_order':'deterministic shuffled balanced repeats','hardware':torch.cuda.get_device_name(),
        'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(),'records':records,'online_vs_batch_mismatches':mismatches}
    write(e.out/(a.phase+'-latency.json'),report)
    print({k:v for k,v in report.items() if k not in ('records','online_vs_batch_mismatches')},flush=True)

if __name__=='__main__':main()
