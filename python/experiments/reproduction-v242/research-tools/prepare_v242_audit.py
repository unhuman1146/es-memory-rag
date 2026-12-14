from pathlib import Path
root=Path('D:/moyuan-next-20261116/tools')
text=(root/'audit_external_dependence.py').read_text(encoding='utf-8').replace('v241','v242')
(root/'audit_external_dependence_v242.py').write_text(text,encoding='utf-8')
