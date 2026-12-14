from pathlib import Path
import sys,os,tempfile,json,hashlib,time
ROOT=Path(__file__).resolve().parents[1];RC4=ROOT.parent/'Moyuan-ZH-Evidence-RC4'
sys.path.insert(0,str(RC4/'product'))
from support import RC3,RC2,PRIOR,PREV,KAG,SEAL,HOME,POLICY,read,readzip,save,sha,digest,normalized,permit,load_file
src=load_file('rc4_public_source',RC4/'product/source.py')
LOG=ROOT/'logs';TMP=ROOT/'scratch'
sys.path.insert(0,str(ROOT/'product'))
for k in ('TEMP','TMP','TMPDIR','HF_HOME','TORCH_HOME','TRITON_CACHE_DIR','CUDA_CACHE_PATH','TORCHINDUCTOR_CACHE_DIR','MPLCONFIGDIR','XDG_CACHE_HOME','NUMBA_CACHE_DIR'):
    os.environ[k]=str(TMP)
tempfile.tempdir=str(TMP)
def fingerprint(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
