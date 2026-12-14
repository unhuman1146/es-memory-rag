"""Validate prediction completeness without opening any new test labels."""
from pathlib import Path
import json,hashlib
root=Path('D:/moyuan-next-20261116');out=root/'runs/v242/evaluation'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert not (out/'test-opened.json').exists(), 'validation must precede label opening'
config=read(out/'frozen-policy.json');complete=read(out/'predictions-complete.json')
assert complete['frozen_policy_sha256']==sha(out/'frozen-policy.json')
counts={}
for split in config['splits']:
    folder=root/('runs/v242/sealed_external' if split=='external_en' else 'runs/v24/sealed' if split in ('old_en','regression_zh') else 'runs/v242/sealed')
    alias={'old_en':'test_external','regression_zh':'test_cn'}.get(split,split)
    queries={r['id']:r for r in read(folder/(alias+'.queries.json'))};corpora=read(folder/'corpora.json')
    path=out/(split+'-predictions.json');rows=read(path)
    assert len(rows)==len(queries) and {r['id'] for r in rows}==set(queries)
    assert sha(path)==complete['predictions_sha256'][split]
    for row in rows:
        q=queries[row['id']];permitted={d['id'] for d in corpora[q['group']] if d['metadata']['turn']<q['cutoff']}
        assert row['rankings']['routed']==row['selected_result'] and row['exact_online_execution']
        for ranking in row['rankings'].values():assert len(ranking)==len(set(ranking)) and 0<len(ranking)<=10 and set(ranking)<=permitted
    counts[split]=len(rows)
(out/'pre-opening-validation.json').write_text(json.dumps({'counts':counts,'no_new_test_labels_read':True,
    'complete_manifest_sha256':sha(out/'predictions-complete.json'),'policy_sha256':sha(out/'frozen-policy.json')},indent=2)+'\n',encoding='utf-8')
print(counts)
