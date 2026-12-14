import os,json,ctypes,sys,collections
from pathlib import Path
root=Path(__file__).resolve().parents[1]
scope=list(json.loads((root.parent/'Moyuan-ZH-Recall-RC6/logs/storage-after.json').read_text('utf8'))['scope'])+[str(root)]
win=ctypes.windll.kernel32.GetCompressedFileSizeW
win.argtypes=[ctypes.c_wchar_p,ctypes.POINTER(ctypes.c_ulong)];win.restype=ctypes.c_ulong
seen=set();dirs=set();sizes={};big=collections.Counter()
for base in map(Path,scope):
    total=0;pending=[base]
    while pending:
        try:
            p=pending.pop();stat=p.stat();uid=stat.st_dev,stat.st_ino
            if uid in dirs:continue
            dirs.add(uid)
            with os.scandir(p) as it:
                for e in it:
                    try:
                        if e.is_dir(follow_symlinks=False):
                            if not e.is_symlink() and not (e.stat(follow_symlinks=False).st_file_attributes&1024):pending.append(Path(e.path))
                            continue
                        st=os.stat(e.path,follow_symlinks=False);fid=st.st_dev,st.st_ino
                        if st.st_file_attributes&1024 or not st.st_ino or fid in seen:continue
                        seen.add(fid);hi=ctypes.c_ulong();lo=win(e.path,ctypes.byref(hi))
                        if lo==0xffffffff:continue
                        size=(hi.value<<32)+lo;total+=size
                        if size>10000000:
                            rel=Path(e.path).relative_to(base);big[str(base.joinpath(*rel.parts[:2]))]+=size
                    except OSError:pass
        except OSError:pass
    sizes[str(base)]=total
out={'scope':sizes,'lower_bound':sum(sizes.values()),'large_file_groups':big.most_common(20)}
(root/'logs'/('storage-'+sys.argv[1]+'.json')).write_text(json.dumps(out,ensure_ascii=False),encoding='utf8')
print(out['lower_bound'],big.most_common(4),flush=True)

