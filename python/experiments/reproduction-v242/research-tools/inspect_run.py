from pathlib import Path
import json,sys
def read_report(p):return json.loads(p.read_text(encoding='utf-8'))
sys.stdout.reconfigure(encoding='utf-8')
for value in sys.argv[1:]:
    if value=='status':
        folder=Path('D:/moyuan-next-20261116/runs/v241/evaluation')
        vectors=list((folder/'cache').glob('group-LongMemEval-*.npy'))
        print({'external_indices_complete':len(vectors),'external_total':48,
            'prediction_files':[p.name for p in folder.glob('*-predictions.json')],
            'new_labels_opened':(folder/'test-opened.json').exists()})
        continue
    p=Path(value)
    if not p.is_absolute():p=Path('D:/moyuan-next-20261116/runs/v241')/value
    print(str(p))
    if not p.exists():print('not yet present');continue
    if p.suffix=='.json':
        data=json.loads(p.read_text(encoding='utf-8'))
        if 'input_files' in data:data={k:v for k,v in data.items() if k not in ('input_files','skipped')}
        if 'records' in data:data={k:v for k,v in data.items() if k not in ('records','online_vs_batch_mismatches')}
        if 'selected' in data:
            s=data['selected'];data={'feasible':s['feasible'],'macro':s['macro'],'pairs':s['mean_pairs'],'routes':s['routes'],
                'metrics':{o:{m:{k:v for k,v in values.items() if k in ('ndcg10','recall10')} for m,values in methods.items() if m in ('routed','student','legacy','calibrated','fixed32')} for o,methods in s['metrics'].items()}}
        if 'comparisons' in data and 'checks' in data:
            data={k:v for k,v in data.items() if k not in ('metrics','comparisons')}|{
                'metrics':{m:v for m,v in read_report(p)['metrics'].items() if m in ('student','calibrated','fixed32','routed','legacy')},
                'comparisons':{m:v for m,v in read_report(p)['comparisons'].items() if m in (read_report(p)['fixed_comparator'],'fixed32','legacy','student')}}
        print(json.dumps(data,ensure_ascii=False))
    else:print('\n'.join(p.read_text(encoding='utf-8',errors='replace').splitlines()[-5:]))
