"""Run-local paths; prior experiments and model assets are read-only."""
from pathlib import Path
import os,sys,tempfile,importlib.util
ROOT=Path(__file__).resolve().parents[1];LOG=ROOT/'logs';TMP=ROOT/'scratch';RC3=ROOT.parent/'Moyuan-ZH-Token-RC3'
sys.path.insert(0,str(RC3/'product'))
from holdout import RC2,PRIOR,PREV,KAG,SEAL,HOME,POLICY,REV,URL,SOURCE_HASH,read,readzip,save,sha,digest,normalized
for k in ('TEMP','TMP','TMPDIR','HF_HOME','TORCH_HOME','TRITON_CACHE_DIR','CUDA_CACHE_PATH','TORCHINDUCTOR_CACHE_DIR','MPLCONFIGDIR','XDG_CACHE_HOME','NUMBA_CACHE_DIR'):
    os.environ[k]=str(TMP)
tempfile.tempdir=str(TMP)
def load_file(key,path):
    spec=importlib.util.spec_from_file_location(key,path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
def permit(q,docs):
    return [i for i,d in enumerate(docs) if d['metadata'].get('owner',q['group'])==q['group'] and d['metadata']['turn']<q['cutoff']]
