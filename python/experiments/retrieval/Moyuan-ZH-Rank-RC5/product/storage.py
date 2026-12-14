import ctypes,json,os,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1];log=root/'logs'
scope=list(json.loads((root.parent/'Moyuan-ZH-Evidence-RC4/logs/storage-after.json').read_text('utf8'))['scope'])+[str(root)]
win=ctypes.windll.kernel32.GetCompressedFileSizeW
win.argtypes=[ctypes.c_wchar_p,ctypes.POINTER(ctypes.c_ulong)];win.restype=ctypes.c_ulong
seen=set();sizes={}
for base in scope:
    total=0
    for path,dirs,files in os.walk(base):
        for n in files:
            p=os.path.join(path,n)
            try:
                st=os.stat(p)
                if st.st_size<1000000 or not st.st_ino:continue
                inode=(st.st_dev,st.st_ino)
                if inode in seen:continue
                hi=ctypes.c_ulong();lo=win(p,ctypes.byref(hi))
                if lo!=0xffffffff:total+=lo+(hi.value<<32);seen.add(inode)
            except OSError:pass
    sizes[base]=total
with (log/('storage-'+sys.argv[1]+'.json')).open('x',encoding='utf8') as f:json.dump({'scope':sizes,'lower_bound':sum(sizes.values())},f,ensure_ascii=False)
print(sum(sizes.values()))
