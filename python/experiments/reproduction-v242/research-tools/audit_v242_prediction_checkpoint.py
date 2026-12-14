"""Read-only audit of a completed split while all new gold remains sealed."""
from pathlib import Path
import hashlib,json
root=Path('D:/moyuan-next-20261116');source=root/'moyuan-2.4.2';run=root/'runs/v242';out=run/'evaluation'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert not (out/'test-opened.json').exists()
config=read(out/'frozen-policy.json')
for rel,digest in config['source_files'].items():assert sha(source/rel)==digest
queries={r['id']:r for r in read(run/'sealed/test_zh.queries.json')};corpora=read(run/'sealed/corpora.json');rows=read(out/'test_zh-predictions.json')
assert len(rows)==len(queries)==768
assert {r['id'] for r in rows}==set(queries)
methods=None
for row in rows:
    item=queries[row['id']];permitted={d['id'] for d in corpora[item['group']] if d['metadata']['turn']<item['cutoff']}
    if methods is None:methods=set(row['rankings'])
    assert set(row['rankings'])==methods
    assert row['exact_online_execution'] and row['selected_result']==row['rankings']['routed']
    assert row['pairs']<=8 and row['language']=='zh'
    for ids in row['rankings'].values():assert len(ids)==len(set(ids)) and set(ids)<=permitted
report={'split':'test_zh','queries':len(rows),'methods':sorted(methods),'source_freeze_verified':True,
    'prediction_scope_verified':True,'chinese_neural_pair_cap_verified':True,'gold_still_unopened':True,'predictions_sha256':sha(out/'test_zh-predictions.json')}
(out/'prediction-checkpoint-audit.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8');print(json.dumps(report))
