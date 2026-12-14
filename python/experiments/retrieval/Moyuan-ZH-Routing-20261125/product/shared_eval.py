"""Local paths, inputs and real inference. Keep per-collection indexes in RAM."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
ROOT=Path(__file__).resolve().parents[1]
LOG=ROOT/'logs';TMP=ROOT/'scratch'
PREV=ROOT.parent/'Moyuan-ZH-Experiment-20261125'
KAG=ROOT.parent/'Moyuan-KAG-Experiment-20261125'
sys.path.insert(0,str(KAG/'product'))
from experiment_common import HOME, BASE, POLICY, SEAL, sha, read, write
sys.path.insert(0,str(PREV/'product'))
sys.path.insert(0,str(ROOT/'product'))
for key in ('TEMP','TMP','TMPDIR','HF_HOME','TORCH_HOME','TRITON_CACHE_DIR','CUDA_CACHE_PATH','TORCHINDUCTOR_CACHE_DIR','MPLCONFIGDIR','XDG_CACHE_HOME','NUMBA_CACHE_DIR'):
    os.environ[key]=str(TMP)
tempfile.tempdir=str(TMP)
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4',
                  TOKENIZERS_PARALLELISM='false',CUDA_CACHE_DISABLE='1',PYTHONDONTWRITEBYTECODE='1')
def digest(x):
    return hashlib.sha256(x.encode()).hexdigest()
def local_models():
    import jieba
    if not jieba.dt.initialized:
        jieba.dt.FREQ,jieba.dt.total=jieba.dt.gen_pfdict(jieba.dt.get_dict_file());jieba.dt.initialized=True
    import torch
    from moyuan.adaptive_experts import ExpertPolicy
    from moyuan.adapters.qwen3 import Qwen3Embedding,Qwen3Reranker
    torch.set_num_threads(4)
    cfg=read(POLICY)
    params={k:v for k,v in cfg['parameters'].items() if k in ('rrf_k','dense_weight','candidate_limit')}
    emb=Qwen3Embedding(HOME/'models/Qwen3-Embedding-0.6B',device='cuda',batch_size=32,cache_entries=0)
    ranker=Qwen3Reranker(HOME/'models/Qwen3-Reranker-0.6B',device='cuda',batch_size=32)
    emb.encode_queries(['热身']);ranker.score('热身',['热身'])
    return emb,ranker,ExpertPolicy(cfg['experts']),params
def make_index(docs,models):
    import numpy as np
    from moyuan.adaptive_experts import AdaptiveExpertIndex
    emb,ranker,policy,params=models
    order=sorted(range(len(docs)),key=lambda i:(len(docs[i]['text']),i))
    vec=np.empty((len(docs),1024),dtype=np.float32)
    for off in range(0,len(order),256):
        ix=order[off:off+256];vec[ix]=emb.encode_documents([docs[i]['text'] for i in ix])
    index=AdaptiveExpertIndex(docs,emb,ranker,vectors=vec,experts=policy,**params)
    return index
def quality(ids,gold):
    import math
    discount=[1/math.log2(i+2) for i in range(10)]
    want=set(gold);return (sum(d for i,d in zip(ids,discount) if i in want)/sum(discount[:len(want)]),len(set(ids[:10])&want)/len(want))

