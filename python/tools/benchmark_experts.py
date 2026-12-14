"""Development pipeline for 2.4.x expert routing; sealed tests stay unopened."""
import argparse
from collections import Counter
import hashlib,json,math
from pathlib import Path
import sys,time
from benchmark_memory import PROJECT,read,write,sha,measures
from moyuan.cascade_retrieval import NumericalTrees,export_trees,CANDIDATE_FEATURES
from moyuan.tree_runtime import FastNumericalTrees as NumericalTrees
from moyuan.expert_retrieval import ExpertMemoryIndex,EXPERT_FEATURES


class Experiment:
    def __init__(self,root):
        import torch
        torch.set_num_threads(4)
        from moyuan.adapters.qwen3 import Qwen3Embedding,Qwen3Reranker
        self.root=root;self.seal=root/'runs/v242/sealed';self.out=root/'runs/v242/evaluation';self.cache=self.out/'cache'
        self.cache.mkdir(parents=True,exist_ok=True)
        protocol=read(self.seal/'seal.json')
        for name,digest in protocol['files'].items():
            if sha(self.seal/name)!=digest:raise ValueError('sealed file changed')
        self.corpora=read(self.seal/'corpora.json')
        self.corpora.update(read(root/'runs/v24/sealed/corpora.json'))
        self.models={n:read(root/'models'/n/'asset-manifest.json') for n in ('Qwen3-Embedding-0.6B','Qwen3-Reranker-0.6B')}
        self.embedding=Qwen3Embedding(root/'models/Qwen3-Embedding-0.6B',device='cuda',batch_size=48,cache_entries=0)
        self.reranker=Qwen3Reranker(root/'models/Qwen3-Reranker-0.6B',device='cuda',batch_size=16)
        self.legacy_config=read(root/'runs/v24/evaluation/frozen-policy.json')['cascade']['student']
        self.legacy=NumericalTrees(self.legacy_config,feature_count=len(CANDIDATE_FEATURES));self.indices={}

    def items(self,split):
        old=self.root/'runs/v24/sealed'
        if split=='external_en':
            folder=self.root/'runs/v242/sealed_external'
            protocol=read(folder/'seal.json')
            for name,digest in protocol['files'].items():
                if sha(folder/name)!=digest:raise ValueError('external sealed file changed')
            self.corpora.update(read(folder/'corpora.json'))
            return read(folder/(split+'.queries.json'))
        if split in ('train_zh','train_en','dev_zh','dev_en','test_zh','test_en','router_train_zh','router_train_en'):return read(self.seal/(split+'.queries.json'))
        source={'old_train':'train','old_dev':'dev','old_en':'test_external','regression_zh':'test_cn'}[split]
        items=read(old/(source+'.queries.json'))
        for r in items:r['language']='en' if split=='old_en' else 'zh';r['cluster']=r['group']
        if split=='old_en':
            for r in items:
                n=int(r['group'].split('Chat_')[1].split('_')[0]);r['cluster']='REALTALK-component-'+str(0 if n<=4 else 1 if n<=7 else 2)
        return items

    def gold(self,split):
        if (split.startswith('test') or split=='external_en') and not (self.out/'test-opened.json').exists():raise ValueError('sealed test labels remain closed')
        if split=='external_en':return read(self.root/'runs/v242/sealed_external/external_en.gold.json')
        source={'old_train':'train','old_dev':'dev','old_en':'test_external','regression_zh':'test_cn'}.get(split)
        return read((self.root/'runs/v24/sealed' if source else self.seal)/((source or split)+'.gold.json'))

    def index(self,group):
        import numpy as np
        if group in self.indices:return self.indices[group]
        docs=self.corpora[group]
        key=hashlib.sha256((json.dumps(docs,ensure_ascii=False)+json.dumps(self.models['Qwen3-Embedding-0.6B'])+sha(PROJECT/'src/moyuan/adapters/qwen3.py')).encode()).hexdigest()[:20]
        choices=[self.root/'runs/evaluation/cache'/f'group-{group}-{key}.npy',self.root/'runs/v24/evaluation/cache'/f'group-{group}-{key}.npy',self.root/'runs/v241/evaluation/cache'/f'group-{group}-{key}.npy',self.cache/f'group-{group}-{key}.npy']
        path=next((p for p in choices if p.exists()),choices[-1])
        if path.exists():vectors=np.load(path,allow_pickle=False)
        else:vectors=self.embedding.encode_documents([d['text'] for d in docs]);np.save(path,vectors)
        index=ExpertMemoryIndex(docs,self.embedding,self.reranker,vectors=vectors,legacy=self.legacy,rrf_k=10,dense_weight=.5)
        self.indices[group]=index;return index

    def features(self,split,*,online=False):
        import numpy as np
        stamp={'features':sha(PROJECT/'src/moyuan/expert_retrieval.py'),'base':sha(PROJECT/'src/moyuan/cascade_retrieval.py'),
               'seal':sha(self.seal/'seal.json'),'legacy':sha(self.root/'runs/v24/evaluation/frozen-policy.json')}
        if split=='external_en':stamp['external_seal']=sha(self.root/'runs/v242/sealed_external/seal.json')
        if online:stamp['query_encoding']='one query per model call, matching online requests'
        path=self.cache/(split+('-online-features.json' if online else '-features.json'))
        if path.exists():
            data=read(path)
            if data['stamp']==stamp:return data['rows']
        items=self.items(split)
        vectors=(self.embedding.encode_queries([r['query']])[0] for r in items) if online else self.embedding.encode_queries([r['query'] for r in items])
        rows=[]
        for n,(item,q) in enumerate(zip(items,vectors),1):
            index=self.index(item['group']);allowed=[i for i,d in enumerate(index.documents) if d['metadata']['turn']<item['cutoff']]
            c=index.expert_candidates(item['query'],allowed=allowed,query_vector=q)
            rows.append({'id':item['id'],'group':item['group'],'cluster':item['cluster'],'language':item['language'],
                'features':c['expert_features'].tolist(),'indices':c['indices'],'ids':[index.documents[i]['id'] for i in c['indices']],
                'plain':c['plain'][:32],'legacy':c['legacy_scores'].tolist()})
            if n%100==0:print(json.dumps({'features':split,'queries':n,'total':len(items)}),flush=True)
        write(path,{'stamp':stamp,'rows':rows});return rows


def fit_ranker(rows,gold,rounds=160):
    import numpy as np
    import lightgbm as lgb
    x=np.concatenate([r['features'] for r in rows]);y=np.concatenate([[int(i in gold[r['id']]) for i in r['ids']] for r in rows])
    params={'objective':'lambdarank','label_gain':[0,1],'num_leaves':15,'min_data_in_leaf':100,'learning_rate':.04,
            'lambda_l2':10,'verbosity':-1,'num_threads':4,'deterministic':True,'force_col_wise':True,'seed':20261117}
    model=lgb.train(params,lgb.Dataset(x,label=y,group=[len(r['ids']) for r in rows],feature_name=list(EXPERT_FEATURES)),num_boost_round=rounds)
    config=export_trees(model)
    np.testing.assert_allclose(model.predict(x[:200]),NumericalTrees(config,feature_count=len(EXPERT_FEATURES)).predict(x[:200]),atol=1e-10)
    return config


def cheap_metrics(rows,gold,student):
    import numpy as np
    metrics={m:[] for m in ('hybrid','legacy','student')}
    for row in rows:
        mapping=dict(zip(row['indices'],row['ids']))
        predictions={'hybrid':[mapping[i] for i in row['plain']],
                     'legacy':[row['ids'][j] for j in np.argsort(-np.asarray(row['legacy']),kind='stable')],
                     'student':[row['ids'][j] for j in np.argsort(-student.predict(row['features']),kind='stable')]}
        for m,ids in predictions.items():metrics[m].append(measures(ids,gold[row['id']]))
    return {m:{k:sum(r[k] for r in values)/len(values) for k in values[0]} for m,values in metrics.items()}


def base(experiment):
    if (experiment.out/'test-opened.json').exists():raise ValueError('test opened; no tuning')
    train=[];gold={};dev={}
    for split in ('old_train','train_zh','train_en','old_en'):
        rows=experiment.features(split);labels=experiment.gold(split)
        if split=='old_en':rows=[r for r in rows if r['cluster']=='REALTALK-component-0']
        train.extend(rows);gold.update(labels)
    for split in ('old_dev','dev_zh','dev_en'):
        dev[split]=(experiment.features(split),experiment.gold(split))
    choices=[]
    for rounds in (120,240):
        cfg=fit_ranker(train,gold,rounds);model=NumericalTrees(cfg,feature_count=len(EXPERT_FEATURES))
        metrics={split:cheap_metrics(rows,labels,model) for split,(rows,labels) in dev.items()}
        macro=sum(m['student']['ndcg10'] for m in metrics.values())/len(metrics)
        choices.append({'rounds':rounds,'metrics':metrics,'macro':macro,'student':cfg})
        print(json.dumps({'rounds':rounds,'metrics':metrics}),flush=True)
    best=max(choices,key=lambda x:x['macro'])
    write(experiment.out/'base-model.json',{'schema':1,'feature_names':list(EXPERT_FEATURES),'student':best['student'],'legacy':experiment.legacy_config})
    write(experiment.out/'base-dev-report.json',{'selected_rounds':best['rounds'],'choices':[{k:v for k,v in c.items() if k!='student'} for c in choices],
        'training_queries':len(train),'old_REALTalk_role':'component 0 base training; component 1 calibration; component 2 validation, not a fresh test'})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--stage',choices=['base'],required=True);args=p.parse_args()
    experiment=Experiment(args.root);base(experiment)

if __name__=='__main__':main()
