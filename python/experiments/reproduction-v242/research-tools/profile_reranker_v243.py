from pathlib import Path
import sys,json,time,statistics
root=Path('D:/moyuan-next-20261116');sys.path[:0]=[str(root/'moyuan-2.4.3/src'),str(root/'moyuan-2.4.3/tools')]
import torch
from benchmark_experts import Experiment
torch.set_num_threads(4)
ex=Experiment(root);item=ex.items('test_en')[0];idx=ex.index(item['group']);c=idx.expert_candidates(item['query'])
docs=[idx.rerank_text(i,item['query']) for i in c['plain'][:16]]
rr=ex.reranker;rr._load()
print(json.dumps({'gpu':torch.cuda.get_device_name(),'dtype':str(next(rr._model.parameters()).dtype),'attn':rr._model.config._attn_implementation,'flash':torch.backends.cuda.flash_sdp_enabled(),'mem_efficient':torch.backends.cuda.mem_efficient_sdp_enabled(),'chars':[len(x) for x in docs]}),flush=True)
rr.score(item['query'],docs)
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],record_shapes=True) as prof:
    rr.score(item['query'],docs);torch.cuda.synchronize()
print(prof.key_averages().table(sort_by='self_cuda_time_total',row_limit=20),flush=True)
reports=[]
for limit in (512,384,256,192):
    rr.max_length=limit
    for n in (8,16,32):
        ds=(docs+docs)[:n];rr.batch_size=32;rr.score(item['query'],ds);times=[]
        for _ in range(5):
            torch.cuda.synchronize();start=time.perf_counter();values=rr.score(item['query'],ds);torch.cuda.synchronize();times.append(1000*(time.perf_counter()-start))
        report={'max_length':limit,'pairs':n,'median_ms':statistics.median(times),'scores':values[:16]};reports.append(report);print(json.dumps(report),flush=True)
(root/'runs/v243/reranker-profile.json').write_text(json.dumps(reports,indent=2)+'\n',encoding='utf-8')
