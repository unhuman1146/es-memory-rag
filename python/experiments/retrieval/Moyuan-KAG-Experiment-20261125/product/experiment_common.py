"""Paths and selection for this local reproducible experiment."""
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / 'logs'
TMP = ROOT / 'scratch'
HOME = Path(os.getenv('MOYUAN_INPUT_ROOT', 'D:/moyuan-next-20261116'))
SEAL = HOME / 'runs/v243/sealed'
POLICY = HOME / 'runs/v242/evaluation/frozen-policy.json'
BASE = Path(os.getenv('MOYUAN_BASE', str(Path.home()/'Desktop/四方案实测版/申报书生成脚本/.cache/wheel')))
sys.path.insert(0, str(BASE))
def read(path):
    return json.loads(path.read_text(encoding='utf-8'))
def write(path, data):
    if path.exists():
        raise FileExistsError(path)
    temp = path.with_suffix(path.suffix+'.pending')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    temp.replace(path)
def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()
def sample():
    groups = defaultdict(list)
    for lang in ('zh','en'):
        for q in read(SEAL / f'test_{lang}.queries.json'):
            groups[q['group']].append(q)
    return {g: sorted(rows, key=lambda q: hashlib.sha256(('kag247-eval-20261125:'+q['pair_id']).encode()).digest())[:24] for g,rows in sorted(groups.items())}
def environment():
    TMP.mkdir(exist_ok=True)
    for key in ['TEMP','TMP','TMPDIR','HF_HOME','TORCH_HOME','TRITON_CACHE_DIR','CUDA_CACHE_PATH','TORCHINDUCTOR_CACHE_DIR','MPLCONFIGDIR','XDG_CACHE_HOME','NUMBA_CACHE_DIR']:
        folder=TMP/key
        folder.mkdir(exist_ok=True)
        os.environ[key]=str(folder)
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false')
    import tempfile
    tempfile.tempdir=str(TMP/'TEMP')

