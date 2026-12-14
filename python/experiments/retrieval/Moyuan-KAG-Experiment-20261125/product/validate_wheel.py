"""Install the produced wheel offline and exercise its imports and evidence join."""
import base64
import csv
import hashlib
import io
import os
import subprocess
import sys
import zipfile
from importlib.metadata import Distribution
from pathlib import Path
from experiment_common import ROOT, LOG, TMP, environment, sha, write

def main():
    environment()
    wheel, = (ROOT / 'product').glob('moyuan_kag_preview-*.whl')
    target = TMP / 'verified-install'
    if target.exists():
        raise FileExistsError(target)
    env = dict(os.environ, PIP_DISABLE_PIP_VERSION_CHECK='1', PIP_NO_CACHE_DIR='1', PYTHONDONTWRITEBYTECODE='1')
    subprocess.run([sys.executable, '-B', '-m', 'pip', 'install', '--no-index', '--no-compile',
                    '--no-deps', '--target', str(target), str(wheel)], check=True, env=env)
    sys.path.insert(0, str(target))
    import moyuan_kag_learned as plugin
    import moyuan_kag_preview as schema
    from moyuan.version import __version__
    assert __version__ == '2.4.7'
    assert all(target.resolve() == Path(module.__file__).resolve().parent
               for module in (plugin, schema))
    dist, = Distribution.discover(path=[str(target)])
    assert dist.version == '0.1.0' and 'moyuan-memory==2.4.7' in dist.requires
    with zipfile.ZipFile(wheel) as archive:
        record, = [k for k in archive.namelist() if k.endswith('/RECORD')]
        for name, digest, size in csv.reader(io.StringIO(archive.read(record).decode())):
            if name == record:
                continue
            content = (target / name).read_bytes()
            assert archive.read(name) == content and int(size) == len(content)
            expected = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).decode().rstrip('=')
            assert digest == 'sha256=' + expected
    def fact(key, text):
        return {'id':key, 'text':text, 'metadata':{'source_ids':[key]}}
    project = plugin.project_from_query('Where does the lead of Project Hazel work?')
    assert project == 'hazel' and plugin.project_from_query('Where is the airport?') is None
    rows = [fact('a', 'The lead of Project Hazel is Amy.'), fact('b', 'Amy works in York.')]
    assert [d['id'] for d in plugin.evidence_chain(project,rows)] == ['a','b']
    assert plugin.evidence_chain(project,rows[:1]) == []
    assert plugin.evidence_chain(project,rows+[fact('c','Amy does not work in York.')]) == []
    write(LOG/'wheel-validation.json',{'passed':True,'sha256':sha(wheel),'host':__version__,
          'addon':dist.version,'offline_target_install':True,'record_hashes_verified':True,
          'positive_missing_conflict_verified':True})
if __name__=='__main__':
    main()
