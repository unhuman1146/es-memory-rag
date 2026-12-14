"""Re-measure the earlier cross-volume storage scope and verify every retained file."""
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
    root=Path(__file__).resolve().parents[1];log=root/'logs'
    assert not (root/'scratch').exists()
    roots=list(json.loads((root.parent/'Moyuan-ZH-Token-RC3/logs/storage-after.json').read_text('utf8'))['scope'])+[str(root)]
    previous_roots=list(roots)
    extras=[root.parent/'MoyuanLab',Path('D:/moyuan-repair-2.2.1-wheel-venv'),Path('D:/codex-shanhe-qa'),
            Path(os.environ['ProgramFiles'],'WindowsApps','OpenAI.Codex_26.1120.6357.0_x64__2p2nqsd0c76g0')]
    extras.extend(Path(os.environ['ProgramFiles'],'WindowsApps').glob('OpenAI.Codex_*'))
    roots+=list(dict.fromkeys(str(p) for p in extras if p.is_dir() and str(p) not in roots))
    win=ctypes.windll.kernel32.GetCompressedFileSizeW
    win.argtypes=[ctypes.c_wchar_p,ctypes.POINTER(ctypes.c_ulong)];win.restype=ctypes.c_ulong
    seen=set();sizes={}
    for base in roots:
        size=0
        for path,dirs,files in os.walk(base):
            for n in files:
                p=os.path.join(path,n)
                try:
                    s=os.stat(p)
                    if s.st_size<1_000_000 or not s.st_ino:continue
                    key=(s.st_dev,s.st_ino)
                    if key in seen:continue
                    high=ctypes.c_ulong();low=win(p,ctypes.byref(high))
                    if low!=0xffffffff:
                        size+=low+(high.value<<32);seen.add(key)
                except OSError:continue
        sizes[base]=size
    out=log/'storage-after.json'
    out.write_text(json.dumps({'lower_bound_bytes_only_files_at_least_1MB':sum(sizes.values()),'previous_scope_lower_bound':sum(sizes[k] for k in previous_roots),'scope':sizes,'scratch_absent':True},ensure_ascii=False,indent=2),encoding='utf8')
    kit,=(root/'product').glob('*.zip')
    assert sha(kit)==json.loads((log/'package.json').read_text('utf8'))['zip']
    with zipfile.ZipFile(kit) as z:assert z.testzip() is None
    assert sha(log/'rankings.gz')==json.loads((log/'committed.json').read_text('utf8'))['sha']
    sums=root/'SHA256SUMS.json'
    files=[p for p in root.rglob('*') if p.is_file() and p!=sums]
    assert not any(p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT for p in files)
    m={p.relative_to(root).as_posix():sha(p) for p in sorted(files)}
    sums.write_text(json.dumps(m,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
    assert {p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}==set(m)|{sums.name}
    assert all(sha(root/n)==h for n,h in json.loads(sums.read_text('utf8')).items())
    print('verified files',len(files),'retained bytes',sum(p.stat().st_size for p in [*files,sums]),'global lower bound',sum(sizes.values()))
if __name__=='__main__':main()
