from pathlib import Path
import json
p=Path('D:/moyuan-next-20261116/runs/v242/evaluation/expert-dev-report.json');d=json.loads(p.read_text(encoding='utf-8'))
for r in d['selection']:
    v=r['zh_structured']
    if v['valid'] and v['leaves']==15 and v['gain']>=.015:print(v)
