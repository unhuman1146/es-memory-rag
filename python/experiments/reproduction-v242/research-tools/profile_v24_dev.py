from pathlib import Path
import sys,json,time,statistics
ROOT=Path('D:/moyuan-next-20261116')
sys.path.insert(0,str(ROOT/'moyuan-2.4.0/tools'))
from benchmark_cascade import Experiment,read,write
from moyuan.cascade_retrieval import CascadePolicy
from moyuan.learned_retrieval import LearnedMemoryIndex,UtilityRouter

e=Experiment(ROOT);config=read(e.out/'candidate-policy.json');policy=CascadePolicy(config['cascade'])
items=read(e.seal/'dev.queries.json')[::35][:10]
e.embedding.encode_queries(['预热']);e.reranker.score('预热',['预热'])
records=[]
for item in items:
    index=e.index(item['group']);index.cascade=policy;allowed=e.allowed(index,item)
    baseline=LearnedMemoryIndex.__new__(LearnedMemoryIndex);baseline.__dict__=dict(index.__dict__);baseline.router=UtilityRouter()
    for method in ('fixed32','routed'):
        start=time.perf_counter()
        if method=='fixed32':baseline.search(item['query'],allowed=allowed,route='rerank')
        else:index.search(item['query'],allowed=allowed)
        records.append({'method':method,'seconds':time.perf_counter()-start})
result={m:statistics.median(r['seconds'] for r in records if r['method']==m) for m in ('fixed32','routed')}
result['ratio']=result['routed']/result['fixed32'];result['queries']=len(items)
write(e.out/'dev-latency-check.json',result);print(json.dumps(result),flush=True)
