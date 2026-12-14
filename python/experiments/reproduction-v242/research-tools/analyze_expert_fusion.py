import sys,json
from pathlib import Path
root=Path('D:/moyuan-next-20261116');source=root/'moyuan-2.4.1'
sys.path[:0]=[str(source/'tools'),str(source/'src')]
from benchmark_experts import read,write
from benchmark_memory import measures
from moyuan.adaptive_experts import probe_order,score_order
from moyuan.learned_retrieval import rrf
out=root/'runs/v241/evaluation';rows=read(out/'validation-scored.json');gold=read(out/'validation-gold.json')
totals={};counts={};recalls={}
for row in rows:
    origin=row['origin'];counts[origin]=counts.get(origin,0)+1
    mapping=dict(zip(row['indices'],row['ids']));student=[row['indices'][j] for j in score_order(row,row['student'])]
    p={int(k):v for k,v in row['pair_scores'].items()}
    for budget in (8,16,24,32):
        chosen=probe_order(row)[:budget] if budget<24 else row['plain'][:budget]
        neural=sorted(chosen,key=lambda i:(-p[i],i))
        for weight in (.2,.4,.6,.8):
            for k in (5,10,20):
                name=f'b{budget}-w{weight}-k{k}';rank=rrf([student,neural],weights=[1-weight,weight],k=k)
                metric=measures([mapping[i] for i in rank],gold[row['id']]);value=metric['ndcg10']
                totals.setdefault(name,{});totals[name][origin]=totals[name].get(origin,0)+value
                recalls.setdefault(name,{});recalls[name][origin]=recalls[name].get(origin,0)+metric['recall10']
values={name:{origin:value/counts[origin] for origin,value in results.items()} for name,results in totals.items()}
write(out/'fusion-development.json',values)
for origin in counts:print(origin,sorted([(n,v[origin],recalls[n][origin]/counts[origin]) for n,v in values.items()],key=lambda x:-x[1])[:8],flush=True)
print('english24',[(n,v['old_en'],recalls[n]['old_en']/counts['old_en']) for n,v in values.items() if n.startswith('b24-w0.8')],flush=True)
