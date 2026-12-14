"""Seal fresh L2 questions and a completely external REALTALK retrieval test."""
import argparse,hashlib,json,re
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
from benchmark_memory import citation_documents

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);args=p.parse_args()
    root=args.root;out=root/'runs/v24/sealed';out.mkdir(parents=True,exist_ok=True)
    if (out/'seal.json').exists():raise ValueError('already sealed')
    old=read(root/'runs/sealed/seal.json');data=root/'data/groupassist/dataset'
    contexts=read(data/'contexts.json');items=[json.loads(x) for x in (data/'items.jsonl').read_text(encoding='utf-8').splitlines() if x]
    membership={g:s for s,gs in old['groups'].items() for g in gs}
    corpus={g:citation_documents(g,ms) for g,ms in contexts.items()}
    rows={s:[] for s in ('train','dev','test_cn','test_external')};gold={s:{} for s in rows};excluded=Counter()
    previous={re.sub(r'\s+','',x['query']) for x in items if x['kind']=='L1'}
    old_labels=read(root/'runs/sealed/test.gold.json');previous_judged={x for values in old_labels.values() for x in values}
    for item in items:
        group=item['group'];split=membership[group]
        if split=='test' and item['kind']=='L1':continue
        refs=set()
        if item['kind']=='L1':
            for atom in item.get('gt_atoms',[]):refs.update(map(int,re.findall(r'#(\d+)',atom)))
        else:
            for criterion in item['criteria']:
                if criterion.get('kind')=='grounding' and criterion.get('polarity')=='must':
                    refs.update(map(int,re.findall(r'#(\d+)',criterion.get('check','')+' '+criterion.get('source',''))))
        cut=int(item['cut_idx']);allowed={d['metadata']['turn'] for d in corpus[group] if d['metadata']['turn']<cut}
        if not refs or not refs<=allowed:excluded['invalid_or_absent_pre_query_evidence_'+item['kind']]+=1;continue
        if split=='test':
            split='test_cn'
            if re.sub(r'\s+','',item['query']) in previous:excluded['new_test_duplicates_previous_L1_question']+=1;continue
        row={'id':item['iid'],'group':group,'query':item['query'],'cutoff':cut,'kind':item['kind'],'dataset':'GroupAssistBench'}
        rows[split].append(row);gold[split][row['id']]=[f'{group}:{n}' for n in sorted(refs)]
    exposed={re.sub(r'\s+','',x['query']) for s in ('train','dev') for x in rows[s]}
    kept=[]
    for x in rows['test_cn']:
        if re.sub(r'\s+','',x['query']) in exposed:
            excluded['new_test_duplicates_train_dev_question']+=1;del gold['test_cn'][x['id']]
        else:kept.append(x)
    rows['test_cn']=kept
    for file in sorted((root/'data/realtalk/data').glob('Chat_*.json')):
        conversation=read(file);group='REALTALK-'+file.stem;documents=[];mapping={}
        sessions=sorted((k for k in conversation if re.fullmatch(r'session_\d+',k)),key=lambda k:int(k.split('_')[1]))
        for session in sessions:
            for m in conversation[session]:
                if not str(m.get('clean_text','')).strip():continue
                identity=group+':'+m['dia_id'];mapping[m['dia_id']]=identity
                documents.append({'id':identity,'text':m['speaker']+': '+m['clean_text'],
                    'metadata':{'turn':len(documents),'speaker':m['speaker']}})
        if len(mapping)!=len(documents):raise ValueError('external duplicate evidence ID')
        corpus[group]=documents
        for n,q in enumerate(conversation['qa']):
            evidence=q.get('evidence',[])
            if not evidence or any(e not in mapping for e in evidence):excluded['external_missing_text_evidence']+=1;continue
            identity=f'{group}-Q{n}'
            rows['test_external'].append({'id':identity,'group':group,'query':q['question'],
                'cutoff':len(documents),'kind':str(q['category']),'dataset':'REALTALK'})
            gold['test_external'][identity]=sorted({mapping[e] for e in evidence})
    write(out/'corpora.json',corpus)
    for s in rows:write(out/(s+'.queries.json'),rows[s]);write(out/(s+'.gold.json'),gold[s])
    protocol={'created_utc':datetime.now(timezone.utc).isoformat(),'counts':{s:len(r) for s,r in rows.items()},
        'groups':{s:sorted({r['group'] for r in rs}) for s,rs in rows.items()},
        'exclusions':dict(excluded),'previous_L1_test_retired':True,
        'cn_test_new_questions_known_corpus':True,'external_test_entirely_new_source_English':True,
        'cn_test_reference_overlap_previous_L1':sum(bool(set(v)&previous_judged) for v in gold['test_cn'].values()),
        'primary':'new Chinese L2 must-grounding cited-turn nDCG@10 vs same-model fixed rerank32',
        'gate':{'minimum_ndcg10_gain':.015,'cluster_bootstrap95_lower_above':0,'maximum_recall10_drop':.005,
                'warm_median_latency_ratio_vs_fixed32_max':.8,'warm_p95_ratio_vs_fixed32_max':1.1},
        'secondary':['REALTALK external generalization, English, no tuning','best fixed cascade ablation','Recall@10, MRR@10, pair counts'],
        'timing':'same optimized kernel for baseline and cascade, balanced randomized method order, cold per-request query vectors, warm models',
        'restrictions':['no model sees gold/rubrics/answers','training uses original train groups only; dev uses original dev groups only',
            'freeze source/models/policy before predicting either new test','same gold file must not be used again for tuning',
            'CN corpus reused; cannot claim new unseen conversations','REALTALK has shared speakers; report connected-speaker cluster CI'],
        'datasets':{'GroupAssistBench':{'revision':old['revision'],'license':'CC-BY-NC-4.0'},
                    'REALTALK':read(root/'data/realtalk/manifest.json')},
        'files':{f.name:sha(f) for f in out.glob('*.json')}}
    write(out/'seal.json',protocol)
    print(json.dumps({k:protocol[k] for k in ['counts','exclusions','cn_test_reference_overlap_previous_L1']},ensure_ascii=True))

if __name__=='__main__':main()
