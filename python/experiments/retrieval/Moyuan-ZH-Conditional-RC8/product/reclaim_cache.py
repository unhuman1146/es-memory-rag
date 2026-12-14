"""Remove only the two cached distribution downloads already installed in this experiment runtime."""
from pathlib import Path
import hashlib,json,stat,tarfile,zipfile
from importlib.metadata import version
root=Path('D:/moyuan-next-20261116/pip-cache/http-v2')
assert root.resolve(strict=True)==root
found=[]
for p in root.rglob('*.body'):
    if p.stat().st_size==19214172 and tarfile.is_tarfile(p):
        with tarfile.open(p) as s:
            if {k.name.split('/')[0] for k in s.getmembers()}!={'jieba-0.42.1'}:continue
        assert version('jieba')=='0.42.1';label='jieba 0.42.1'
    elif p.stat().st_size==1360833 and zipfile.is_zipfile(p):
        with zipfile.ZipFile(p) as z:
            if 'lightgbm-4.7.0.dist-info/METADATA' not in z.namelist():continue
        assert version('lightgbm')=='4.7.0';label='lightgbm 4.7.0'
    else:continue
    for f in (p,p.with_suffix('')):
        if f.is_file():
            assert f.resolve(strict=True)==f and root in f.parents and not(f.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT)
            found.append((f,label,f.stat().st_size,hashlib.sha256(f.read_bytes()).hexdigest()))
assert len({v[1] for v in found})==2
for f,*_ in found:f.unlink()
out={'removed':[(str(f),label,n,h) for f,label,n,h in found],'bytes':sum(r[2] for r in found)}
(Path(__file__).resolve().parents[1]/'logs/cache-reclaimed.json').write_text(json.dumps(out),encoding='utf8')
print(out['bytes'])

