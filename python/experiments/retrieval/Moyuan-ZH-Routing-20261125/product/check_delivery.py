"""Recheck delivered bytes, hashes, cleanup and a deduplicated lower bound on existing large files."""
import ctypes
import json
import os
from pathlib import Path
from shared_eval import ROOT,LOG,TMP,read,sha,write
def main():
    assert not TMP.exists() and read(LOG/'cleanup.json')['scratch_removed']
    previous=read(ROOT/'SHA256SUMS.json')
    assert all(sha(ROOT/n)==h for n,h in previous.items())
    home=Path.home()
    roots=[home/'.codex',Path('D:/CodexWorkspace'),home/'Documents/Codex',Path('D:/UserData-Migrated/Codex'),Path('D:/moyuan-next-20261116'),
        Path('D:/moyuan-eval'),home/'AppData/Local/OpenAI/Codex',home/'AppData/Roaming/Codex',home/'AppData/Local/Packages/OpenAI.Codex_2p2nqsd0c76g0',
        ROOT,ROOT.parent/'Moyuan-ZH-Experiment-20261125',ROOT.parent/'Moyuan-KAG-Experiment-20261125']
    try:roots+=list(Path('C:/Program Files/WindowsApps').glob('OpenAI.Codex*'))
    except OSError:pass
    sizes={};seen=set();func=ctypes.windll.kernel32.GetCompressedFileSizeW
    func.argtypes=[ctypes.c_wchar_p,ctypes.POINTER(ctypes.c_ulong)];func.restype=ctypes.c_ulong
    for root in roots:
        size=0
        for dp,dirs,files in os.walk(root):
            for n in files:
                try:
                    p=os.path.join(dp,n)
                    if os.path.getsize(p)<1_000_000:continue
                    st=os.stat(p);k=(st.st_dev,st.st_ino)
                    if not k[1] or k in seen:continue
                    h=ctypes.c_ulong();low=func(p,ctypes.byref(h))
                    if low!=0xffffffff:
                        seen.add(k);size+=(h.value<<32)+low
                except OSError:continue
        sizes[str(root)]=size
    out=LOG/'storage-after.json'
    write(out,{'large_files_deduplicated_lower_bound':sum(sizes.values()),'included_roots':sizes,'logical_size_threshold':1_000_000,
        'existing_global_limit_exceeded':sum(sizes.values())>5_000_000_000,'experiment_scratch_absent':True})
    previous['logs/storage-after.json']=sha(out)
    f=ROOT/'SHA256SUMS.json';pending=ROOT/'checksums.pending'
    pending.write_text(json.dumps(previous,ensure_ascii=False,indent=2)+'\n',encoding='utf8');pending.replace(f)
    files={p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*') if p.is_file()}
    assert files==set(previous)|{'SHA256SUMS.json'} and all(sha(ROOT/n)==h for n,h in previous.items())
    print('final retained',sum((ROOT/n).stat().st_size for n in files),'global lower bound',sum(sizes.values()),'verified',len(previous))
if __name__=='__main__':main()

