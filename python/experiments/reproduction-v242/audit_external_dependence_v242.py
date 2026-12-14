"""Secondary sensitivity analysis for reused LongMemEval evidence sessions."""
from pathlib import Path
import json,math,random
from collections import defaultdict
root=Path('D:/moyuan-next-20261116/runs/v242');out=root/'evaluation'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
assert (out/'test-opened.json').exists()
corpora=read(root/'sealed_external/corpora.json');gold=read(root/'sealed_external/external_en.gold.json')
predictions=read(out/'external_en-predictions.json');groups=sorted(corpora);parent={g:g for g in groups}
all_sessions={g:{d['metadata']['session_id'] for d in docs} for g,docs in corpora.items()}
evidence_sessions={g:{d['metadata']['session_id'] for d in docs if d['id'] in gold[g]} for g,docs in corpora.items()}
def find(g):
    while parent[g]!=g:g=parent[g]
    return g
shared_background=shared_evidence=0
for n,a in enumerate(groups):
    for b in groups[n+1:]:
        shared_background+=bool(all_sessions[a]&all_sessions[b])
        if evidence_sessions[a]&evidence_sessions[b]:
            shared_evidence+=1;parent[find(a)]=find(b)
def ndcg(ids,relevant):
    return sum(1/math.log2(n+2) for n,i in enumerate(ids[:10]) if i in relevant)/sum(1/math.log2(n+2) for n in range(min(len(relevant),10)))
deltas=defaultdict(list)
for r in predictions:deltas[find(r['group'])].append(ndcg(r['rankings']['routed'],gold[r['id']])-ndcg(r['rankings']['fixed32'],gold[r['id']]))
values=list(deltas.values());ci=None
if len(values)>1:
    rng=random.Random(9173);samples=[]
    for _ in range(10000):
        chosen=[rng.choice(values) for _ in values];samples.append(sum(map(sum,chosen))/sum(map(len,chosen)))
    samples.sort();ci=[samples[249],samples[9749]]
report={'queries':len(groups),'pairs_sharing_any_session':shared_background,'pairs_sharing_gold_evidence_session':shared_evidence,
    'evidence_session_components':len(values),'component_sizes':sorted(map(len,values)),
    'routed_vs_fixed32_evidence_cluster_ci95':ci,
    'status':'secondary sensitivity analysis, not a new preregistered primary endpoint',
    'limitation':'query-level bootstrap does not imply independent users; reused background histories can correlate retrieval errors'}
(out/'external-dependence-audit.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8');print(json.dumps(report),flush=True)
