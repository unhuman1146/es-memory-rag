"""Verify the final deliverable after the bounded scratch cleanup and inventory."""
import hashlib,json,stat,zipfile
from pathlib import Path
root=Path(__file__).resolve().parents[1];log=root/'logs'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text('utf8'))
assert not (root/'scratch').exists() and read(log/'cleanup.json')['scratch_absent']
kit,=(root/'product').glob('*.zip')
assert sha(kit)==read(log/'package.json')['zip'] and sha(log/'rankings.gz')==read(log/'committed.json')['sha']
with zipfile.ZipFile(kit) as z:assert z.testzip() is None and len([n for n in z.namelist() if n.endswith('.whl')])==9
for k,v in read(log/'ready.json')['code'].items():assert sha(root/'product'/k)==v
out=root/'SHA256SUMS.json';files=[p for p in root.rglob('*') if p.is_file() and p!=out]
assert not any(p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT for p in files)
sums={p.relative_to(root).as_posix():sha(p) for p in sorted(files)}
with out.open('x',encoding='utf8') as f:json.dump(sums,f,ensure_ascii=False,indent=2)
assert all(sha(root/p)==v for p,v in read(out).items())
assert {p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}==set(sums)|{out.name}
print('verified',len(sums),'artifacts',sum(p.stat().st_size for p in files)+out.stat().st_size,'bytes, global lower bound',read(log/'storage-after.json')['lower_bound'])
