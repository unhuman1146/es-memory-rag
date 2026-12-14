from pathlib import Path
import json,sys,hashlib
sys.stdout.reconfigure(encoding='utf-8')
root=Path('D:/moyuan-next-20261116');dest=root/'data/lifebench-v2';run=root/'runs/v243'
names=['yuxiaowei','yuxiaowen','fenghaoran','yemingxuan','sunyuwei','songyajing','yinhao','lumingqiang','leimingxuan','maxiulan']
order=sorted(range(10),key=lambda i:hashlib.sha256(('moyuan243-lifebench-split|'+names[i]).encode()).hexdigest())
split={'development':order[:2],'test':order[2:],'identities':names,'source':'LifeBench2, fictional personas; paired translations share split'}
p=run/'lifebench-split.json'
if p.exists():assert json.loads(p.read_text(encoding='utf-8'))==split
else:p.write_text(json.dumps(split,indent=2)+'\n',encoding='utf-8')
print('split',split)
for lang,suffix in [('zh',''),('en','_en')]:
    data=json.loads((dest/f'lifebench_locomo_conversation_format_v2.0_3380QA{suffix}.json').read_text(encoding='utf-8'))
    d=data[order[0]]
    print(lang,'DEVELOPMENT ONLY',d['sample_id'])
    print('conversation schema',list(d['conversation'])[:7])
    for k,v in list(d['conversation'].items())[:4]:print(k,str(v)[:1500])
    print('dev qa example',json.dumps(d['qa'][:2],ensure_ascii=False))
    print('dev qa keys',sorted(set(k for q in d['qa'] for k in q)))
