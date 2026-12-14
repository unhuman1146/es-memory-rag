"""Build a local release from the original wheel and the four audited source changes."""
import difflib
import hashlib
import zipfile
from pathlib import Path
from wheel.wheelfile import WheelFile

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
INSTALLED = ROOT / 'venv/Lib/site-packages'
BASE = '2.4.7'
LOCAL = '2.4.7+ctxreuse.1'
OLD_INFO = f'moyuan_memory-{BASE}.dist-info/'
NEW_INFO = f'moyuan_memory-{LOCAL}.dist-info/'
FILES = {'moyuan/storage.py','moyuan/service.py','moyuan/scripts/memory_engine.py','moyuan/cli.py'}
old = SRC / f'moyuan_memory-{BASE}-py3-none-any.whl'
new = SRC / f'moyuan_memory-{LOCAL}-py3-none-any.whl'
assert hashlib.sha256(old.read_bytes()).hexdigest() == '85e8aa765f7951b4ca9e1071cff28d735a15d534415a4d1d54fa80c533f94a55'
diffs = []
with zipfile.ZipFile(old) as source, WheelFile(new,'w') as output:
    for name in source.namelist():
        if name == OLD_INFO+'RECORD':
            continue
        data = source.read(name)
        if name in FILES:
            updated = (INSTALLED/name).read_bytes()
            a,b = (s.decode('utf8').replace('\r\n','\n').splitlines(keepends=True) for s in (data,updated))
            diffs.extend(difflib.unified_diff(a,b,'a/src/'+name,'b/src/'+name))
            data = updated
        elif name == 'moyuan/version.py':
            assert data.count(f"__version__ = '{BASE}'".encode()) == 1
            data = data.replace(f"__version__ = '{BASE}'".encode(),f"__version__ = '{LOCAL}'".encode())
        elif name == OLD_INFO+'METADATA':
            marker = f'\nVersion: {BASE}'.encode()
            assert data.count(marker) == 1
            data = data.replace(marker,f'\nVersion: {LOCAL}'.encode())
        output.writestr(name.replace(OLD_INFO,NEW_INFO,1),data)
(SRC/'patch-context-sqlite-reuse.diff').write_bytes(''.join(diffs).encode('utf8'))
with WheelFile(new) as package, zipfile.ZipFile(old) as source:
    assert sorted(n.replace(NEW_INFO,OLD_INFO,1) for n in package.namelist()) == sorted(source.namelist())
    for name in package.namelist():
        original = name.replace(NEW_INFO,OLD_INFO,1)
        actual = package.read(name)  # WheelFile verifies each populated RECORD hash on read
        if original in FILES:
            assert actual == (INSTALLED/original).read_bytes()
        elif original not in {'moyuan/version.py',OLD_INFO+'METADATA',OLD_INFO+'RECORD'}:
            assert actual == source.read(original)
print(new, 'bytes',new.stat().st_size,'sha256',hashlib.sha256(new.read_bytes()).hexdigest())
