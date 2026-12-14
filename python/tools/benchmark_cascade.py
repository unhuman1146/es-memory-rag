"""Train on old training groups, freeze, then score two new sealed holdouts once."""
import argparse
from collections import Counter
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import sys
import time

from benchmark_memory import PROJECT, read, write, sha, measures, aggregate, bootstrap
from moyuan.cascade_retrieval import (CascadeMemoryIndex, CascadePolicy, NumericalTrees,
    CANDIDATE_FEATURES, BUDGETS, export_trees, route_features)


SOURCE_FILES = ['src/moyuan/cascade_retrieval.py','src/moyuan/learned_retrieval.py',
    'src/moyuan/adapters/qwen3.py','src/moyuan/learned_memory.py','tools/benchmark_cascade.py',
    'tools/prepare_cascade_benchmark.py','tools/time_cascade.py']


class Experiment:
    def __init__(self, root):
        import torch
        torch.set_num_threads(4)
        from moyuan.adapters.qwen3 import Qwen3Embedding,Qwen3Reranker
        self.root=root;self.seal=root/'runs/v24/sealed';self.out=root/'runs/v24/evaluation'
        self.out.mkdir(parents=True,exist_ok=True);self.cache=self.out/'cache';self.cache.mkdir(exist_ok=True)
        protocol=read(self.seal/'seal.json')
        for file,digest in protocol['files'].items():
            if sha(self.seal/file)!=digest:raise ValueError('sealed input changed: '+file)
        self.corpus=read(self.seal/'corpora.json');self.indices={}
        self.models={name:read(root/'models'/name/'asset-manifest.json') for name in ('Qwen3-Embedding-0.6B','Qwen3-Reranker-0.6B')}
        self.embedding=Qwen3Embedding(root/'models/Qwen3-Embedding-0.6B',device='cuda',batch_size=48,cache_entries=0)
        self.reranker=Qwen3Reranker(root/'models/Qwen3-Reranker-0.6B',device='cuda',batch_size=16)

    def index(self,group):
        import numpy as np
        if group in self.indices:return self.indices[group]
        docs=self.corpus[group]
        key=hashlib.sha256((json.dumps(docs,ensure_ascii=False)+json.dumps(self.models['Qwen3-Embedding-0.6B'])+sha(PROJECT/'src/moyuan/adapters/qwen3.py')).encode()).hexdigest()[:20]
        path=self.root/'runs/evaluation/cache'/f'group-{group}-{key}.npy'
        if not path.exists():path=self.cache/f'group-{group}-{key}.npy'
        if path.exists():vectors=np.load(path,allow_pickle=False)
        else:
            vectors=self.embedding.encode_documents([d['text'] for d in docs]);np.save(path,vectors)
            print(json.dumps({'indexed':group,'documents':len(docs)}),flush=True)
        index=CascadeMemoryIndex(docs,self.embedding,self.reranker,vectors=vectors,rrf_k=10,dense_weight=.5)
        self.indices[group]=index
        return index

    def allowed(self,index,item):
        return [i for i,d in enumerate(index.documents) if d['metadata']['turn']<item['cutoff']]

    def features(self,split):
        import numpy as np
        path=self.cache/(split+'-features.json')
        stamp={'source':sha(PROJECT/'src/moyuan/cascade_retrieval.py'),'seal':sha(self.seal/'seal.json'),
               'embedding':self.models['Qwen3-Embedding-0.6B'],'adapter':sha(PROJECT/'src/moyuan/adapters/qwen3.py')}
        if path.exists():
            data=read(path)
            if data['stamp']==stamp:return data['rows']
        items=read(self.seal/(split+'.queries.json'))
        vectors=self.embedding.encode_queries([x['query'] for x in items])
        rows=[]
        for n,(item,q) in enumerate(zip(items,vectors),1):
            index=self.index(item['group']);c=index.candidates(item['query'],allowed=self.allowed(index,item),query_vector=q)
            rows.append({'id':item['id'],'group':item['group'],'kind':item['kind'],
                'indices':c['indices'],'features':c['features'].tolist(),'plain':c['plain'][:32],
                'ids':[index.documents[i]['id'] for i in c['indices']]})
            if n%100==0:print(json.dumps({'features':split,'count':n}),flush=True)
        write(path,{'stamp':stamp,'rows':rows});return rows

    def pairs(self,split,rows,students):
        items={x['id']:x for x in read(self.seal/(split+'.queries.json'))}
        started=time.monotonic()
        for n,(row,student) in enumerate(zip(rows,students),1):
            index=self.index(row['group']);item=items[row['id']]
            chosen=sorted(range(len(student)),key=lambda j:(-float(student[j]),row['indices'][j]))[:32]
            indices=list(dict.fromkeys(row['plain']+[row['indices'][j] for j in chosen]))
            payload={'query':item['query'],'ids':[index.documents[i]['id'] for i in indices],
                     'texts_sha256':hashlib.sha256(json.dumps([index.documents[i]['text'] for i in indices]).encode()).hexdigest(),
                     'model':self.models['Qwen3-Reranker-0.6B'],'adapter':sha(PROJECT/'src/moyuan/adapters/qwen3.py')}
            key=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
            path=self.cache/('pairs-'+key+'.json')
            if path.exists():scores=read(path)
            else:
                scores=index.reranker.score(item['query'],[index.documents[i]['text'] for i in indices]);write(path,scores)
            row['pair_scores']={str(i):float(v) for i,v in zip(indices,scores)}
            row['student']=[float(v) for v in student]
            row['route_features']=route_features(row['features'],student).tolist()
            if n%20==0:print(json.dumps({'pairs':split,'queries':n,'total':len(rows),'seconds':round(time.monotonic()-started,1)}),flush=True)
        write(self.out/(split+'-scored.json'),rows)


def train_student(rows,gold,rounds=120):
    import lightgbm as lgb
    import numpy as np
    x=np.concatenate([r['features'] for r in rows]);y=np.concatenate([[int(i in gold[r['id']]) for i in r['ids']] for r in rows])
    data=lgb.Dataset(x,label=y,group=[len(r['ids']) for r in rows],feature_name=list(CANDIDATE_FEATURES))
    params={'objective':'lambdarank','metric':'ndcg','ndcg_eval_at':[10],'label_gain':[0,1],
            'num_leaves':15,'min_data_in_leaf':100,'learning_rate':.04,'lambda_l2':10,
            'feature_fraction':.9,'verbosity':-1,'num_threads':4,'deterministic':True,'force_col_wise':True,'seed':20261116}
    model=lgb.train(params,data,num_boost_round=rounds)
    export=export_trees(model)
    np.testing.assert_allclose(model.predict(x[:1000]),NumericalTrees(export,feature_count=len(CANDIDATE_FEATURES)).predict(x[:1000]),atol=1e-10)
    return export


def rankings(row,blend):
    scores={int(i):v for i,v in row['pair_scores'].items()};mapping=dict(zip(row['indices'],row['ids']))
    # Plain top32 is always contained in the student candidate pool.
    result={'hybrid':[mapping[i] for i in row['plain']],
            'fixed32':[mapping[i] for i in sorted(row['plain'],key=lambda i:(-scores[i],i))]}
    for budget in BUDGETS:
        order=CascadeMemoryIndex.combine(row['indices'],row['student'],scores,budget,blend)
        result['cascade'+str(budget)]=[mapping[i] for i in order]
    return result


def routed_rows(rows,policy):
    out=[]
    for row in rows:
        ranks=rankings(row,policy.blend);budget=policy.choose(row['features'],row['student'])
        ranks['routed']=ranks['cascade'+str(budget)]
        out.append({'id':row['id'],'group':row['group'],'kind':row['kind'],'rankings':ranks,'budget':budget,
                    'actual_pairs':min(budget,len(row['indices']))})
    return out


def fit(experiment):
    import numpy as np
    import lightgbm as lgb
    out=experiment.out
    if (out/'test-opened.json').exists():raise ValueError('holdouts opened; no more tuning')
    train=experiment.features('train');dev=experiment.features('dev')
    tg=read(experiment.seal/'train.gold.json');dg=read(experiment.seal/'dev.gold.json')
    # Select student complexity on development groups only.
    choices=[]
    for rounds in (80,160):
        config=train_student(train,tg,rounds);model=NumericalTrees(config,feature_count=len(CANDIDATE_FEATURES))
        students=[model.predict(r['features']) for r in dev]
        metric=sum(measures([r['ids'][j] for j in np.argsort(-s,kind='stable')],dg[r['id']])['ndcg10'] for r,s in zip(dev,students))/len(dev)
        choices.append({'rounds':rounds,'student':config,'dev_ndcg10':metric})
    best=max(choices,key=lambda c:c['dev_ndcg10']);write(out/'student-selection.json',{'choices':[{k:v for k,v in c.items() if k!='student'} for c in choices]})
    write(out/'student.json',best)
    print(json.dumps({'student_selection':{k:v for k,v in best.items() if k!='student'}}),flush=True)
    # All router training utilities use out-of-group candidate scores.
    groups=sorted({r['group'] for r in train},key=lambda g:hashlib.sha256(g.encode()).hexdigest())
    folds={g:n%4 for n,g in enumerate(groups)};students=[None]*len(train)
    for fold in range(4):
        config=train_student([r for r in train if folds[r['group']]!=fold],tg,best['rounds'])
        model=NumericalTrees(config,feature_count=len(CANDIDATE_FEATURES))
        for n,r in enumerate(train):
            if folds[r['group']]==fold:students[n]=model.predict(r['features'])
    experiment.pairs('train',train,students)
    final=NumericalTrees(best['student'],feature_count=len(CANDIDATE_FEATURES))
    experiment.pairs('dev',dev,[final.predict(r['features']) for r in dev])
    x=np.asarray([r['route_features'] for r in train]);candidates=[]
    for blend in (0,.2,.4,.6):
        tr=[rankings(r,blend) for r in train]
        y=np.asarray([[measures(r['cascade'+str(b)],tg[row['id']])['ndcg10'] for b in BUDGETS] for row,r in zip(train,tr)])
        # Predict gain relative to the cheap student, making budget decisions
        # about marginal relevance rather than query difficulty alone.
        y=y-y[:,0:1]
        for leaves in (7,15):
            trees=[]
            for column in range(len(BUDGETS)):
                model=lgb.train({'objective':'regression','num_leaves':leaves,'min_data_in_leaf':80,
                    'learning_rate':.03,'lambda_l2':20,'verbosity':-1,'num_threads':4,
                    'deterministic':True,'force_col_wise':True,'seed':20261116},
                    lgb.Dataset(x,label=y[:,column]),num_boost_round=100)
                trees.append(export_trees(model))
            for cost in (0,.01,.025,.05,.075):
                config={'schema':1,'feature_names':list(CANDIDATE_FEATURES),'student':best['student'],
                        'router':trees,'blend':blend,'cost':cost}
                policy=CascadePolicy(config);pred=routed_rows(dev,policy)
                candidates.append({'config':config,'metrics':aggregate(pred,dg,'routed'),
                    'pairs':sum(r['budget'] for r in pred)/len(pred),'budgets':dict(Counter(r['budget'] for r in pred)),
                    'leaves':leaves})
    # Maximize development quality subject to a mean budget of twenty pairs;
    # avoid discarding a measurable quality gain merely to shave small costs.
    feasible=[c for c in candidates if c['pairs']<=20] or candidates
    selected=max(feasible,key=lambda c:(c['metrics']['ndcg10'],-c['pairs']))
    write(out/'candidate-policy.json',{'cascade':selected['config'],'parameters':{'rrf_k':10,'dense_weight':.5,'candidate_limit':32}})
    pred=routed_rows(dev,CascadePolicy(selected['config']))
    metrics={name:aggregate(pred,dg,name) for name in pred[0]['rankings']}
    write(out/'dev-report.json',{'metrics':metrics,'selected':{k:v for k,v in selected.items() if k!='config'},
        'selection':[{**{k:v for k,v in c.items() if k!='config'},'blend':c['config']['blend'],'cost':c['config']['cost']} for c in candidates],
        'crossfit_groups':folds,'best_fixed_cascade':max(('cascade'+str(b) for b in BUDGETS),key=lambda m:metrics[m]['ndcg10'])})
    print(json.dumps({'dev_metrics':metrics,'selected_pairs':selected['pairs'],'budgets':selected['budgets']}),flush=True)


def freeze(experiment):
    if (experiment.out/'test-opened.json').exists():raise ValueError('holdouts already opened')
    config=read(experiment.out/'candidate-policy.json')
    config.update(created_utc=datetime.now(timezone.utc).isoformat(),
        source_files={f:sha(PROJECT/f) for f in SOURCE_FILES},seal_sha256=sha(experiment.seal/'seal.json'),models=experiment.models,
        best_fixed_cascade=read(experiment.out/'dev-report.json')['best_fixed_cascade'],
        license_note='Noncommercial evaluation artifact derived from CC-BY-NC-4.0 GroupAssistBench; not bundled in wheel')
    write(experiment.out/'frozen-policy.json',config)
    print(json.dumps({'frozen_policy_sha256':sha(experiment.out/'frozen-policy.json')}),flush=True)


def source_check(experiment,config):
    if {f:sha(PROJECT/f) for f in SOURCE_FILES}!=config['source_files']:raise ValueError('frozen code changed')
    if sha(experiment.seal/'seal.json')!=config['seal_sha256'] or experiment.models!=config['models']:raise ValueError('frozen input changed')


def test(experiment):
    out=experiment.out;config=read(out/'frozen-policy.json');source_check(experiment,config)
    if (out/'test-opened.json').exists():raise ValueError('one-shot holdouts already opened')
    policy=CascadePolicy(config['cascade']);predictions={}
    # Both prediction files are completed and hashed before either gold is opened.
    for split in ('test_cn','test_external'):
        rows=experiment.features(split)
        experiment.pairs(split,rows,[policy.student.predict(r['features']) for r in rows])
        predictions[split]=routed_rows(rows,policy)
        write(out/(split+'-predictions.json'),predictions[split])
    write(out/'test-opened.json',{'created_utc':datetime.now(timezone.utc).isoformat(),
        'frozen_policy_sha256':sha(out/'frozen-policy.json'),
        'predictions_sha256':{s:sha(out/(s+'-predictions.json')) for s in predictions}})
    for split,rows in predictions.items():
        gold=read(experiment.seal/(split+'.gold.json'))
        metrics={name:aggregate(rows,gold,name) for name in rows[0]['rankings']}
        if split=='test_external':
            # Three connected components of shared speakers, not ten independent dyads.
            for row in rows:
                n=int(row['group'].split('Chat_')[1].split('_')[0])
                row['group']='speaker-component-'+str(0 if n<=4 else 1 if n<=7 else 2)
        comparison=bootstrap(rows,gold,'routed','fixed32')
        fixed=bootstrap(rows,gold,'routed',config['best_fixed_cascade'])
        gate=(comparison['delta']>=.015 and comparison['ci95'][0]>0 and metrics['routed']['recall10']>=metrics['fixed32']['recall10']-.005)
        report={'queries':len(rows),'metrics':metrics,'routed_vs_fixed32':comparison,'routed_vs_best_fixed_cascade':fixed,
            'best_fixed_cascade_selected_on_dev':config['best_fixed_cascade'],'quality_gate_passed':gate,
            'budgets':dict(Counter(r['budget'] for r in rows)),'mean_pairs':sum(r['actual_pairs'] for r in rows)/len(rows),
            'frozen_policy_sha256':sha(out/'frozen-policy.json'),'predictions_sha256':sha(out/(split+'-predictions.json')),
            'seal_sha256':sha(experiment.seal/'seal.json'),
            'limitations':['citation retrieval, not generated-answer quality','not third-party double blind',
                'Chinese questions are new but reuse previous Chinese test conversations; 169 share evidence turns with prior L1 questions',
                'external English text-only corpus; 104 questions excluded for absent text evidence; only 3 independent speaker components']}
        if split=='test_external':
            report['routed_vs_fixed32']['resampling_unit']='connected speaker component'
            report['routed_vs_best_fixed_cascade']['resampling_unit']='connected speaker component'
        write(out/(split+'-report.json'),report);print(json.dumps({split:report}),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--stage',choices=['fit','freeze','test'],required=True);args=p.parse_args()
    experiment=Experiment(args.root)
    {'fit':fit,'freeze':freeze,'test':test}[args.stage](experiment)


if __name__=='__main__':main()
