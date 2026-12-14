"""Actual-model, group-held-out memory retrieval evaluation. See prepare script.

dev: tune hybrid and inspect candidate methods using dev labels only.
fit: fit route utility on train; select policy on dev and seal code/config.
test: one frozen evaluation, prediction file written before opening gold labels.
"""
import argparse
from collections import Counter
from datetime import datetime,timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/'src'))


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def write(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def citation_documents(group,messages):
    """A citation identifies a turn, so preserve all rows sharing that turn.

    The public corpus has three duplicated turn IDs across two groups. Do not
    silently pick one text, invent separate gold IDs, or discard questions.
    This normalization uses only corpus rows, never relevance labels.
    """
    turns={}
    for message in sorted(messages,key=lambda x:int(x[0])):
        if not str(message[2]).strip():continue
        turn=int(message[0]);text=f'{message[1]}: {message[2]}'
        row=turns.setdefault(turn,{'id':f'{group}:{turn}','texts':[],
                                  'metadata':{'turn':turn,'speaker':message[1]}})
        if text not in row['texts']:row['texts'].append(text)
    return [{'id':r['id'],'text':'\n'.join(r['texts']),'metadata':r['metadata']}
            for r in turns.values()]


def measures(ids,relevant,k=10):
    relevant=set(relevant);top=list(dict.fromkeys(ids))[:k]
    found=[i for i,x in enumerate(top) if x in relevant]
    ideal=sum(1/math.log2(i+2) for i in range(min(k,len(relevant))))
    return {'ndcg10':sum(1/math.log2(i+2) for i in found)/ideal if ideal else 0,
            'recall10':len(found)/len(relevant) if relevant else 0,
            'mrr10':1/(found[0]+1) if found else 0,'hit10':float(bool(found))}


def aggregate(rows,gold,route):
    metrics=[measures(x['rankings'][route],gold[x['id']]) for x in rows]
    return {key:sum(m[key] for m in metrics)/max(1,len(metrics)) for key in ('ndcg10','recall10','mrr10','hit10')}


class Experiment:
    def __init__(self,args):
        import numpy as np
        import torch
        torch.set_num_threads(4)
        from moyuan.adapters.qwen3 import Qwen3Embedding,Qwen3Reranker
        self.args=args;self.seal=read(args.seal/'seal.json')
        for f,expected in self.seal['source_files'].items():
            if sha(args.data/f)!=expected:raise ValueError('dataset changed: '+f)
        for f,expected in self.seal['split_files'].items():
            if sha(args.seal/f)!=expected:raise ValueError('split changed: '+f)
        self.contexts=read(args.data/'contexts.json')
        self.embedding=Qwen3Embedding(args.models/'Qwen3-Embedding-0.6B',device=args.device,batch_size=48,cache_entries=0)
        self.reranker=Qwen3Reranker(args.models/'Qwen3-Reranker-0.6B',device=args.device,batch_size=16)
        self.indices={};self.query_cache={};self.doc_contexts={}
        self.out=args.output;self.out.mkdir(exist_ok=True,parents=True)
        self.cache=self.out/'cache';self.cache.mkdir(exist_ok=True)
        self.model_manifests={name:read(args.models/name/'asset-manifest.json') for name in ('Qwen3-Embedding-0.6B','Qwen3-Reranker-0.6B')}
        self.fingerprint={f:sha(PROJECT/f) for f in ['src/moyuan/learned_retrieval.py','src/moyuan/adapters/qwen3.py','tools/benchmark_memory.py','tools/prepare_memory_benchmark.py']}

    def index(self,group):
        import numpy as np
        from moyuan.learned_retrieval import LearnedMemoryIndex
        if group in self.indices:return self.indices[group]
        docs=citation_documents(group,self.contexts[group])
        key=hashlib.sha256((json.dumps(docs,ensure_ascii=False)+json.dumps(self.model_manifests['Qwen3-Embedding-0.6B'])+self.fingerprint['src/moyuan/adapters/qwen3.py']).encode()).hexdigest()[:20]
        path=self.cache/f'group-{group}-{key}.npy'
        if path.exists():vectors=np.load(path,allow_pickle=False)
        else:
            started=time.monotonic();vectors=self.embedding.encode_documents([x['text'] for x in docs]);np.save(path,vectors)
            print(json.dumps({'indexed_group':group,'messages':len(docs),'seconds':round(time.monotonic()-started,2)}),flush=True)
        index=LearnedMemoryIndex(docs,self.embedding,self.reranker,vectors=vectors)
        self.indices[group]=index
        self.doc_contexts[group]={i:doc['text']+'\n此前对话：\n'+'\n'.join(x['text'][:240] for x in docs[max(0,i-2):i]) for i,doc in enumerate(docs)}
        return index

    def inputs(self,item):
        index=self.index(item['group'])
        allowed=[i for i,d in enumerate(index.documents) if d['metadata']['turn']<item['cutoff']]
        recent=[index.documents[i]['text'][:240] for i in allowed[-4:]]
        return index,allowed,recent

    def vectors(self,items):
        import numpy as np
        from moyuan.learned_retrieval import query_with_context
        payload=[]
        for item in items:
            _,_,recent=self.inputs(item)
            payload.extend([item['query'],query_with_context(item['query'],recent)])
        key=hashlib.sha256((json.dumps(payload,ensure_ascii=False)+json.dumps(self.model_manifests['Qwen3-Embedding-0.6B'])+self.fingerprint['src/moyuan/adapters/qwen3.py']).encode()).hexdigest()[:20]
        path=self.cache/f'queries-{key}.npy'
        if path.exists():vectors=np.load(path,allow_pickle=False)
        else:vectors=self.embedding.encode_queries(payload);np.save(path,vectors)
        return {item['id']:(vectors[2*i],vectors[2*i+1]) for i,item in enumerate(items)}

    def retrieve(self,item,vectors,parameters):
        index,allowed,recent=self.inputs(item)
        index.rrf_k=parameters['rrf_k'];index.dense_weight=parameters['dense_weight']
        q,c=vectors[item['id']]
        return index,index.retrieve(item['query'],allowed=allowed,recent=recent,query_vector=q,context_vector=c)

    def hybrid_grid(self,items,gold,vectors):
        results=[]
        for k in (10,30,60):
            for weight in (.3,.5,.7):
                parameters={'rrf_k':k,'dense_weight':weight,'candidate_limit':32}
                rows=[]
                for item in items:
                    index,retrieved=self.retrieve(item,vectors,parameters)
                    rows.append({'id':item['id'],'rankings':{'hybrid':[index.documents[i]['id'] for i in retrieved['plain'][:64]]}})
                metrics=aggregate(rows,gold,'hybrid');results.append({'parameters':parameters,'metrics':metrics})
        results.sort(key=lambda x:x['metrics']['ndcg10'],reverse=True)
        write(self.out/'hybrid-dev-grid.json',results)
        return results[0]['parameters']

    def predictions(self,items,vectors,parameters,*,split):
        rows=[];started=time.monotonic()
        for n,item in enumerate(items,1):
            index,retrieved=self.retrieve(item,vectors,parameters)
            key=hashlib.sha256((item['id']+item['query']+json.dumps(parameters,sort_keys=True)+json.dumps(self.fingerprint,sort_keys=True)+
                json.dumps(self.model_manifests,sort_keys=True)+sha(self.args.seal/'seal.json')).encode()).hexdigest()[:24]
            path=self.cache/f'prediction-{key}.json'
            if path.exists():row=read(path)
            else:
                row={'id':item['id'],'group':item['group'],'difficulty':item['difficulty'],
                     'query_origin':item.get('query_origin'),'features':retrieved['features'],'rankings':{},'seconds':{}}
                for route in ('hybrid','rerank','context'):
                    t=time.monotonic()
                    order,scores=index.score_route(retrieved,route,contexts=self.doc_contexts[item['group']])
                    row['rankings'][route]=[index.documents[i]['id'] for i in order]
                    row['seconds'][route]=time.monotonic()-t
                row['candidate64']={mode:[index.documents[i]['id'] for i in retrieved[mode][:64]] for mode in ('plain','context')}
                write(path,row)
            rows.append(row)
            if n%10==0:print(json.dumps({'split':split,'queries':n,'total':len(items),'elapsed':round(time.monotonic()-started,1)}),flush=True)
        write(self.out/(split+'-predictions.json'),rows)
        return rows


def source_check(experiment,freeze):
    if experiment.fingerprint!=freeze['source_files']:raise ValueError('frozen retrieval/evaluator source changed')
    if sha(experiment.args.seal/'seal.json')!=freeze['seal_sha256']:raise ValueError('dataset seal changed')
    if experiment.model_manifests!=freeze['models']:raise ValueError('model revision/manifest changed')


def add_routing(rows,policy):
    from moyuan.learned_retrieval import UtilityRouter
    router=UtilityRouter(policy)
    for row in rows:
        route=router.choose(row['features']);row['chosen_route']=route
        row['rankings']['routed']=row['rankings'][route]


def bootstrap(rows,gold,first,second,replicates=10000):
    import numpy as np
    groups=sorted({x['group'] for x in rows})
    deltas={g:[] for g in groups}
    for row in rows:
        a=measures(row['rankings'][first],gold[row['id']])['ndcg10']
        b=measures(row['rankings'][second],gold[row['id']])['ndcg10']
        deltas[row['group']].append(a-b)
    sums=np.array([sum(deltas[g]) for g in groups]);counts=np.array([len(deltas[g]) for g in groups])
    rng=np.random.default_rng(20261116);samples=rng.integers(0,len(groups),size=(replicates,len(groups)))
    values=sums[samples].sum(axis=1)/counts[samples].sum(axis=1)
    return {'delta':float(sums.sum()/counts.sum()),'ci95':[float(x) for x in np.quantile(values,[.025,.975])],
            'resampling_unit':'chat group','groups':len(groups),'replicates':replicates}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('data','seal','models','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--stage',choices=['dev','fit','test'],required=True)
    parser.add_argument('--device',default='cuda')
    args=parser.parse_args()
    experiment=Experiment(args)
    if args.stage in ('dev','fit'):
        if (args.output/'test-report.json').exists():raise ValueError('test already opened; do not tune this holdout again')
        dev=read(args.seal/'dev.queries.json');dg=read(args.seal/'dev.gold.json')
        dv=experiment.vectors(dev)
        parameters=experiment.hybrid_grid(dev,dg,dv)
        dr=experiment.predictions(dev,dv,parameters,split='dev')
        metrics={route:aggregate(dr,dg,route) for route in ('hybrid','rerank','context')}
        write(args.output/'dev-report.json',{'parameters':parameters,'metrics':metrics})
        print(json.dumps({'dev':metrics,'parameters':parameters}),flush=True)
        if args.stage=='dev':return
        train=read(args.seal/'train.queries.json');tg=read(args.seal/'train.gold.json')
        tr=experiment.predictions(train,experiment.vectors(train),parameters,split='train')
        from moyuan.learned_retrieval import UtilityRouter
        utilities=[[measures(row['rankings'][route],tg[row['id']])['ndcg10'] for route in ('hybrid','rerank','context')] for row in tr]
        choices=[]
        for regularization in (1,10,100):
            for margin in (0,.01,.03):
                router=UtilityRouter.fit([x['features'] for x in tr],utilities,regularization=regularization,gain_margin=margin)
                add_routing(dr,router.config)
                choices.append({'policy':router.config,'metrics':aggregate(dr,dg,'routed'),
                                'route_counts':dict(Counter(x['chosen_route'] for x in dr))})
        choices.sort(key=lambda x:x['metrics']['ndcg10'],reverse=True)
        selected=choices[0]
        write(args.output/'router-dev-selection.json',choices)
        freeze={'created_utc':datetime.now(timezone.utc).isoformat(),'source_files':experiment.fingerprint,
                'seal_sha256':sha(args.seal/'seal.json'),'models':experiment.model_manifests,
                'parameters':parameters,'policy':selected['policy'],'dev_metrics':selected['metrics'],
                'dev_route_counts':selected['route_counts'],'test_not_used_for_selection':True}
        write(args.output/'frozen-policy.json',freeze)
        print(json.dumps({'frozen_policy_sha256':sha(args.output/'frozen-policy.json'),'selected_dev':selected['metrics']}),flush=True)
        return
    freeze=read(args.output/'frozen-policy.json');source_check(experiment,freeze)
    if (args.output/'test-report.json').exists():raise ValueError('one-shot test already scored')
    items=read(args.seal/'test.queries.json')
    rows=experiment.predictions(items,experiment.vectors(items),freeze['parameters'],split='test')
    add_routing(rows,freeze['policy'])
    write(args.output/'test-predictions.json',rows)
    predictions_hash=sha(args.output/'test-predictions.json')
    # Gold was hashed for integrity only; parse labels for the first time after
    # all model predictions are written. It is never a retrieval/model input.
    gold=read(args.seal/'test.gold.json')
    metrics={route:aggregate(rows,gold,route) for route in ('hybrid','rerank','context','routed')}
    comparison=bootstrap(rows,gold,'routed','hybrid')
    strongest=bootstrap(rows,gold,'routed','rerank')
    promote=(comparison['delta']>=.03 and comparison['ci95'][0]>0 and
             metrics['routed']['recall10']>=metrics['hybrid']['recall10']-.01)
    report={'created_utc':datetime.now(timezone.utc).isoformat(),'queries':len(rows),'metrics':metrics,
            'routed_vs_hybrid':comparison,'routed_vs_same_reranker':strongest,'promotion_gate_passed':promote,
            'route_counts':dict(Counter(x['chosen_route'] for x in rows)),
            'frozen_policy_sha256':sha(args.output/'frozen-policy.json'),'predictions_sha256':predictions_hash,
            'seal_sha256':sha(args.seal/'seal.json'),'source_files':experiment.fingerprint,
            'corpus_normalization':'merge all nonempty rows with same group/turn citation ID; preserve every distinct speaker/text',
            'candidate_recall64':{route:sum(len(set(row['candidate64'][route])&set(gold[row['id']]))/len(gold[row['id']]) for row in rows)/len(rows) for route in ('plain','context')},
            'by_difficulty':{d:{route:aggregate([x for x in rows if x['difficulty']==d],gold,route) for route in ('hybrid','rerank','context','routed')} for d in sorted({x['difficulty'] for x in rows})},
            'limitations':['retrieval citation-turn metric, not official generated-answer score','not third-party double blind','public pretrained model contamination cannot be excluded','timings exclude indexing/model load and use cached query vectors'],
    }
    write(args.output/'test-report.json',report)
    print(json.dumps(report,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
