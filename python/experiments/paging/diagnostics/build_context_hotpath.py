"""Build the local hot-path wheel from the previously verified connection-reuse wheel."""
import difflib
import hashlib
import tempfile
from pathlib import Path

from wheel.wheelfile import WheelFile

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
INSTALLED = ROOT / 'venv/Lib/site-packages'
OLD, NEW = '2.4.7+ctxreuse.1', '2.4.7+ctxreuse.2'
CHANGES = {'moyuan/service.py', 'moyuan/storage.py', 'moyuan/scripts/memory_engine.py'}


def build():
    old_name, new_name = (f'moyuan_memory-{v}-py3-none-any.whl' for v in (OLD, NEW))
    old_info, new_info = (f'moyuan_memory-{v}.dist-info/' for v in (OLD, NEW))
    old = SRC / old_name
    assert hashlib.sha256(old.read_bytes()).hexdigest() == '2291381e0b89c567d355750239b5ceb59f28898a65af24df0e3d5222a9c14ad3'
    diff = []
    with tempfile.TemporaryDirectory(dir=ROOT / '.agent-tmp') as tmp, WheelFile(old) as before:
        pending = Path(tmp) / new_name
        with WheelFile(pending, 'w') as after:
            for name in before.namelist():
                if name == old_info + 'RECORD':
                    continue
                data = before.read(name)
                if name in CHANGES:
                    updated = (INSTALLED / name).read_bytes()
                    lines = [b.decode().splitlines(keepends=True) for b in (data.replace(b'\r\n', b'\n'),
                                                                             updated.replace(b'\r\n', b'\n'))]
                    diff.extend(difflib.unified_diff(*lines, 'a/src/' + name, 'b/src/' + name))
                    data = updated
                elif name == 'moyuan/version.py' or name == old_info + 'METADATA':
                    marker = (f"__version__ = '{OLD}'" if name.endswith('version.py') else f'\nVersion: {OLD}').encode()
                    assert data.count(marker) == 1
                    data = data.replace(marker, marker.replace(OLD.encode(), NEW.encode()))
                after.writestr(name.replace(old_info, new_info, 1), data)
        with WheelFile(pending) as check:
            assert sorted(n.replace(new_info, old_info, 1) for n in check.namelist()) == sorted(before.namelist())
            for name in check.namelist():
                old_path = name.replace(new_info, old_info, 1)
                content = check.read(name)
                if old_path in CHANGES:
                    assert content == (INSTALLED / old_path).read_bytes()
                elif old_path not in {old_info + 'METADATA', old_info + 'RECORD', 'moyuan/version.py'}:
                    assert content == before.read(old_path)
        pending.replace(SRC / new_name)
    (SRC / 'patch-context-hotpath.diff').write_bytes(''.join(diff).encode())
    print(new_name, hashlib.sha256((SRC / new_name).read_bytes()).hexdigest())


if __name__ == '__main__':
    build()
