from pathlib import Path
import sys,os,tempfile
ROOT=Path(__file__).resolve().parents[1];RC7=ROOT.parent/'Moyuan-ZH-Order-RC7'
sys.path.insert(0,str(RC7/'product'))
from env7 import RC6,RC5,RC4,RC3,RC2,PRIOR,PREV,KAG,SEAL,HOME,POLICY,read,readzip,save,sha,digest,normalized,permit,load_file,src,fingerprint,hashlib,json,time
LOG=ROOT/'logs';TMP=ROOT/'scratch'
sys.path.insert(0,str(ROOT/'product'))
for k in ('TEMP','TMP','TMPDIR','HF_HOME','TORCH_HOME','TRITON_CACHE_DIR','CUDA_CACHE_PATH','TORCHINDUCTOR_CACHE_DIR','MPLCONFIGDIR','XDG_CACHE_HOME','NUMBA_CACHE_DIR'):os.environ[k]=str(TMP)
tempfile.tempdir=str(TMP)
