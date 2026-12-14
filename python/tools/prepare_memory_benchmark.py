"""Seal a group-disjoint, temporal evidence-retrieval adaptation of GroupAssistBench.

This is NOT the official answer-generation benchmark score. Gold atom citations
are used only as retrieval judgments and are never indexed or sent to models.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args=parser.parse_args()
    if (args.output/'seal.json').exists():
        raise SystemExit('Already sealed; never silently replace a holdout split.')
    contexts=json.loads((args.data/'contexts.json').read_text(encoding='utf-8'))
    items=[json.loads(line) for line in (args.data/'items.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    cutoffs=json.loads((args.data/'cutoffs.json').read_text(encoding='utf-8'))
    # All groups appearing in the public first-100-row preview are development
    # only. Their example labels may already have been seen during source review.
    preview={str(x['group']) for x in items[:100]} | {'1197','2810'}
    groups=sorted(contexts, key=lambda g:hashlib.sha256(('moyuan-group-holdout-v1|'+g).encode()).hexdigest())
    unseen=[g for g in groups if g not in preview]
    test=unseen[:12]
    dev=sorted(preview)+unseen[12:12+max(0,10-len(preview))]
    train=[g for g in groups if g not in test and g not in dev]
    memberships={g:s for s,gs in [('train',train),('dev',dev),('test',test)] for g in gs}
    rows={s:[] for s in ('train','dev','test')}
    gold={s:{} for s in rows}
    exclusions=[]
    seen={}
    for item in items:
        if item['kind']!='L1':continue
        group=str(item['group']); cut=int(item['cut_idx'])
        assert cut==int(cutoffs[item['iid']])
        relevant=sorted({int(n) for atom in item.get('gt_atoms',[]) for n in re.findall(r'#(\d+)',atom)})
        available={int(m[0]) for m in contexts[group] if int(m[0])<cut and str(m[2]).strip()}
        if not relevant or not set(relevant)<=available:
            exclusions.append({'id':item['iid'],'reason':'no complete valid pre-cutoff citation set'})
            continue
        split=memberships[group]
        rows[split].append({'id':item['iid'],'group':group,'query':item['query'],'cutoff':cut,
                            'difficulty':item['difficulty'],'query_origin':item.get('query_origin'),
                            'op_type':item.get('op_type')})
        gold[split][item['iid']]=[f'{group}:{n}' for n in relevant]
    # Exact question duplicates across groups are excluded from the held-out
    # split before any model scores exist; no positive-driven corpus sampling.
    exposed={re.sub(r'\s+','',x['query']) for s in ('train','dev') for x in rows[s]}
    kept=[]
    for x in rows['test']:
        if re.sub(r'\s+','',x['query']) in exposed:
            exclusions.append({'id':x['id'],'reason':'exact question duplicate in train/dev'})
            del gold['test'][x['id']]
        else:kept.append(x)
    rows['test']=kept
    args.output.mkdir(parents=True,exist_ok=True)
    for split in rows:
        write(args.output/(split+'.queries.json'),rows[split])
        write(args.output/(split+'.gold.json'),gold[split])
    protocol={
        'version':1,'created_utc':datetime.now(timezone.utc).isoformat(),
        'dataset':'tencent/GroupAssistBench','revision':'a96fc4fd42352efbaf90544c3cfd7a454aba089c',
        'license':'CC-BY-NC-4.0; local noncommercial evaluation; do not bundle raw corpus in code releases',
        'task':'L1 citation-turn retrieval, not official generated-answer quality',
        'split_unit':'entire chat group','groups':{'train':train,'dev':dev,'test':test},
        'counts':{s:len(rows[s]) for s in rows},'messages':sum(len(v) for v in contexts.values()),
        'preview_groups_not_test':sorted(preview),'exclusions':exclusions,
        'temporal_rule':'only message.turn < query.cutoff; no future text, profile facts, gold atoms or answer text are model inputs',
        'primary_metric':'macro nDCG@10 with binary cited-turn relevance',
        'secondary_metrics':['Recall@10','Recall@64','MRR@10','Hit@10','latency','token/pair budget'],
        'baseline':'same Qwen3-Embedding-0.6B + jieba BM25, RRF tuned on dev only',
        'strong_baseline':'same hybrid candidate pool + same Qwen3-Reranker-0.6B',
        'selection':'route utilities fitted on train; hyperparameters selected on dev; frozen code/model/policy hashes before test predictions',
        'promotion_gate':{'ndcg10_absolute_gain_vs_hybrid':0.03,'group_bootstrap_95ci_lower_above':0,
                          'recall10_max_decrease':0.01,'seeds':20261116,'bootstrap_replicates':10000},
        'limitations':['public benchmark may be present in model training; not third-party double blind',
                       'human chat corpus; evaluation queries/labels include authored and pipeline annotations',
                       'group-chat evidence retrieval does not by itself certify personal-memory factual curation or answer generation'],
        'source_files':{f:sha(args.data/f) for f in ['contexts.json','items.jsonl','cutoffs.json','dataset_meta.json']},
        'split_files':{p.name:sha(p) for p in args.output.glob('*.json')},
    }
    write(args.output/'seal.json',protocol)
    print(json.dumps({k:protocol[k] for k in ['counts','messages','preview_groups_not_test']},ensure_ascii=False))


if __name__=='__main__':main()
