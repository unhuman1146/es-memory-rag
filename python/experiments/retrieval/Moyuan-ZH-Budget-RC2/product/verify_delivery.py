"""Measure comparable global physical usage and verify final delivery without recreating scratch."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import stat
import zipfile

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    root=Path(__file__).resolve().parents[1]
    assert not (root/'scratch').exists()
    old=json.loads((root.parent/'Moyuan-ZH-Routing-20261125/logs/storage-after.json').read_text('utf8'))
    roots=[Path(p) for p in old['included_roots']]+[root]
    try:roots.extend(Path('C:/Program Files/WindowsApps').glob('OpenAI.Codex*'))
    except OSError:pass
    win=ctypes.windll.kernel32.GetCompressedFileSizeW
    win.argtypes=[ctypes.c_wchar_p,ctypes.POINTER(ctypes.c_ulong)];win.restype=ctypes.c_ulong
    sizes={};seen=set()
    for base in roots:
        total=0
        for dp,dirs,names in os.walk(base):
            for name in names:
                p=Path(dp)/name
                try:
                    if os.path.getsize(p)<1_000_000:continue
                    s=p.stat();key=(s.st_dev,s.st_ino)
                    if not key[1] or key in seen:continue
                    hi=ctypes.c_ulong();lo=win(str(p),ctypes.byref(hi))
                    if lo!=0xffffffff:
                        seen.add(key);total+=(hi.value<<32)+lo
                except OSError:continue
        sizes[str(base)]=total
    storage=root/'logs/storage-after.json'
    storage.write_text(json.dumps({'comparable_large_files_physical_lower_bound':sum(sizes.values()),
            'large_file_logical_min':1_000_000,'scope':sizes,'scratch_absent':True},indent=2,ensure_ascii=False)+'\n',encoding='utf8')
    kit,=(root/'product').glob('*.zip')
    assert sha(kit)==json.loads((root/'logs/package.json').read_text('utf8'))['zip']
    assert sha(root/'logs/rankings.json.gz')==json.loads((root/'logs/committed.json').read_text('utf8'))['sha']
    with zipfile.ZipFile(kit) as z:assert z.testzip() is None
    sums=root/'SHA256SUMS.json'
    files=[p for p in root.rglob('*') if p.is_file() and p!=sums]
    assert all(not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT for p in files)
    manifest={p.relative_to(root).as_posix():sha(p) for p in sorted(files)}
    sums.write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
    reloaded=json.loads(sums.read_text('utf8'))
    assert {x.relative_to(root).as_posix() for x in root.rglob('*') if x.is_file()}==set(reloaded)|{'SHA256SUMS.json'}
    assert all(sha(root/n)==h for n,h in reloaded.items())
    print('verified',len(manifest),'retained',sum(p.stat().st_size for p in [*files,sums]),'global lower bound',sum(sizes.values()),flush=True)
if __name__=='__main__':main()
