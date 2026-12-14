"""Reuse already opened v241 observations; never inspect v242 test questions/gold."""
from pathlib import Path
import sys,json,hashlib
root=Path('D:/moyuan-next-20261116');project=root/'moyuan-2.4.2'
sys.path.insert(0,str(project/'tools'));sys.path.insert(0,str(project/'src'))
from benchmark_experts import Experiment,read,write,sha
from moyuan.adaptive_experts import ExpertPolicy,probe_order,all_orders
from benchmark_memory import measures
e=Experiment(root);prior=root/'runs/v241/evaluation';policy=ExpertPolicy(read(e.out/'parent-policy.json')['experts'])
assert (prior/'test-opened.json').exists() and not (e.out/'test-opened.json').exists()
rows=[];gold={};stats={}
for lang in ('zh','en'):
    split='router_train_'+lang;items={i['id']:i for i in e.items(split)};gold.update(e.gold(split))
    data=read(prior/'cache'/('test_'+lang+'-features.json'))['rows'];metrics=[]
    for n,r in enumerate(data):
        row={**r,'student':policy.student.predict(r['features']).tolist(),'origin':split,'query':items[r['id']]['query']}
        index=e.index(row['group']);indices=list(dict.fromkeys(row['plain']+probe_order(row)))
        texts=[index.rerank_text(i,row['query']) for i in indices]
        key=hashlib.sha256(json.dumps({'query':row['query'],'texts':texts,'model':e.models['Qwen3-Reranker-0.6B'],
            'batch':32,'length':512,'adapter':sha(project/'src/moyuan/adapters/qwen3.py')},sort_keys=True).encode()).hexdigest()
        path=prior/'cache'/('expert-pairs-'+key+'.json');assert path.exists(),path
        row['pair_scores']={str(i):v for i,v in zip(indices,read(path))};rows.append(row)
        scores={int(k):v for k,v in row['pair_scores'].items()};ranks=all_orders(row,policy.scorer,scores)
        metrics.append({k:measures(v,gold[row['id']])['ndcg10'] for k,v in ranks.items()})
    stats[lang]={k:sum(m[k] for m in metrics)/len(metrics) for k in metrics[0]}
    stats[lang]['oracle']=sum(max(m.values()) for m in metrics)/len(metrics)
    print({'prepared':lang,'queries':len(items),'fixed_and_oracle':stats[lang]},flush=True)
write(e.out/'router-training-scored.json',rows);write(e.out/'router-training-gold.json',gold)
dev=read(e.out/'validation-scored.json');q={}
for split in ('dev_zh','dev_en','old_dev','old_en'):q.update({r['id']:r['query'] for r in e.items(split)})
for r in dev:r['query']=q[r['id']]
write(e.out/'validation-scored.json',dev)
write(e.out/'router-training-provenance.json',{'queries':len(rows),'role':'retired v241 test, never a v242 blind result',
    'parent_label_opening_sha256':sha(prior/'test-opened.json'),'frozen_rankers':sha(e.out/'parent-policy.json'),
    'source_features':{lang:sha(prior/'cache'/('test_'+lang+'-features.json')) for lang in ('zh','en')},'fixed_and_oracle':stats})
e.embedding.close();e.reranker.close()
