import json,sys
from pathlib import Path
root=Path('D:/moyuan-next-20261116');run=root/'runs/v242';out=run/'evaluation'
for name in sys.argv[1:]:
    p=(run/name)
    if not p.exists():p=out/name
    print(p)
    if not p.exists():print('not yet present');continue
    if p.suffix=='.json':
        data=json.loads(p.read_text(encoding='utf-8'))
        if name.endswith('test-results.json'):data={k:data[k] for k in ('version','run_id','run','passed','failures','errors','exit_code')}
        elif 'latency' in name:data={k:v for k,v in data.items() if k not in ('records','online_vs_batch_mismatches')}
        elif 'expert-dev-report' in name:data=data['selected']['regime_selection']
        elif name=='quality-summary.json':
            data={s:{'queries':d['queries'],'fresh':d['fresh_holdout'],'metrics':{m:d['metrics'][m] for m in ('student','calibrated','fixed32','probe8','routed')},
                'comparison':d['comparisons'][d['fixed_comparator']],'checks':d['checks'],'routes':d['routes'],'mean_pairs':d['mean_neural_pairs']} for s,d in data.items()}
        print(json.dumps(data,ensure_ascii=True))
    else:print('\n'.join(p.read_text(encoding='utf-8',errors='replace').splitlines()[-6:]))
