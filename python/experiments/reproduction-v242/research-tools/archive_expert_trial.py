from pathlib import Path
import shutil
import sys
root=Path('D:/moyuan-next-20261116/runs/v241/evaluation')
dest=root/('trials/'+(sys.argv[1] if len(sys.argv)>1 else '01'))
dest.mkdir(parents=True,exist_ok=False)
for name in ('expert-candidate-policy.json','expert-dev-report.json','validation-predictions.json'):
    shutil.copy2(root/name,dest/name)
print(dest)
