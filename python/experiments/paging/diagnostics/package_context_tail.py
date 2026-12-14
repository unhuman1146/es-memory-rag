"""Package the measured source changes, keeping the wheel's release renderer and NOTICE."""
import difflib
import hashlib
import tempfile
from pathlib import Path
from wheel.wheelfile import WheelFile

from context_tail_study import ROOT, TMP, OLD, NEW, OLD_HASH

SRC = ROOT/'src'
INSTALLED = ROOT/'venv/Lib/site-packages'
FILES = {'moyuan/storage.py','moyuan/service.py','moyuan/retrieval.py','moyuan/scripts/memory_engine.py',
         'moyuan/adapters/chat_path.py'}


def changes(name, before):
    live = (INSTALLED/name).read_bytes()
    if name != 'moyuan/adapters/chat_path.py':
        return live
    # Only token counting changed. The experiment venv has a separate, preexisting renderer.
    def function(data):
        start = data.index(b'def estimate_tokens(text):')
        end = data.index(b'def _is_cjk(', start)
        return data[start:end]
    original = function(before)
    expected = function((SRC/'chat_path.2.4.8-dev.py').read_bytes()).replace(b'\r\n',b'\n')
    assert original.replace(b'\r\n',b'\n') == expected
    updated = function(live).replace(b'\r\n',b'\n')
    if b'\r\n' in original:
        updated = updated.replace(b'\n',b'\r\n')
    return before.replace(original,updated,1)


def build():
    base = SRC/f'moyuan_memory-{OLD}-py3-none-any.whl'
    name = f'moyuan_memory-{NEW}-py3-none-any.whl'
    old_info,new_info = (f'moyuan_memory-{v}.dist-info/' for v in (OLD,NEW))
    assert hashlib.sha256(base.read_bytes()).hexdigest() == OLD_HASH
    diff, updated = [], {}
    with tempfile.TemporaryDirectory(dir=TMP) as tmp, WheelFile(base) as source:
        candidate = Path(tmp)/name
        with WheelFile(candidate,'w') as out:
            for key in source.namelist():
                if key == old_info+'RECORD':
                    continue
                data = source.read(key)
                if key in FILES:
                    updated[key] = changes(key,data)
                    lines = [b.decode().replace('\r\n','\n').splitlines(keepends=True) for b in (data, updated[key])]
                    diff.extend(difflib.unified_diff(*lines, 'a/src/'+key,'b/src/'+key))
                elif key in ('moyuan/version.py',old_info+'METADATA'):
                    marker = (f"__version__ = '{OLD}'" if key.endswith('version.py') else f'\nVersion: {OLD}').encode()
                    assert data.count(marker)==1
                    updated[key] = data.replace(marker,marker.replace(OLD.encode(),NEW.encode()))
                out.writestr(key.replace(old_info,new_info,1),updated.get(key,data))
        with WheelFile(candidate) as check:
            assert sorted(k.replace(new_info,old_info,1) for k in check.namelist()) == sorted(source.namelist())
            for key in check.namelist():
                old = key.replace(new_info,old_info,1)
                actual = check.read(key)
                if old != old_info+'RECORD':
                    assert actual == (updated[old] if old in updated else source.read(old))
        candidate.replace(SRC/name)
    (SRC/'patch-context-tail.diff').write_bytes(''.join(diff).encode())
    print(name,hashlib.sha256((SRC/name).read_bytes()).hexdigest())


if __name__ == '__main__':
    build()
