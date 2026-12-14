import json
from pathlib import Path
out=Path('D:/moyuan-next-20261116/runs/v242/evaluation')
q=json.loads((out/'quality-summary.json').read_text(encoding='utf-8'))
for split,r in q.items():
    best=max((k for k in r['metrics'] if k!='routed'),key=lambda k:r['metrics'][k]['ndcg10'])
    print(json.dumps({'split':split,'best_fixed_all':best,'routed_vs_best_all':r['comparisons'][best],
        'legacy':r['metrics']['legacy'],'student':r['metrics']['student'],'routed':r['metrics']['routed'],
        'vs_legacy':r['comparisons']['legacy'],'vs_fixed32':r['comparisons']['fixed32']},ensure_ascii=True))
