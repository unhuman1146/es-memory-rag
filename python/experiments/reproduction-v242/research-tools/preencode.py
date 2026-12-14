import hashlib,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PROJECT=ROOT/'moyuan-2.3.0';sys.path.insert(0,str(PROJECT/'src'))
MODEL=ROOT/'models/Qwen3-Embedding-0.6B'
SIZE=1191586416;CHUNK=8*1024*1024;EXPECTED='0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd'
parts=[ROOT/'parts/Qwen3-Embedding-0.6B/model.safetensors'/f'{i}.part' for i in range(0,SIZE,CHUNK)]
while not all(p.exists() and p.stat().st_size==min(CHUNK,SIZE-i*CHUNK) for i,p in enumerate(parts)):
    time.sleep(10)
if not (MODEL/'model.safetensors').exists():
    digest=hashlib.sha256()
    with (MODEL/'early-weights.tmp').open('wb') as handle:
        for p in parts:
            data=p.read_bytes();handle.write(data);digest.update(data)
    assert digest.hexdigest()==EXPECTED
    (MODEL/'early-weights.tmp').replace(MODEL/'model.safetensors')
entries={}
for p in MODEL.rglob('*'):
    if p.is_file() and '.cache' not in p.parts and p.name!='asset-manifest.json':
        entries[p.relative_to(MODEL).as_posix()]={'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
manifest={'repo':'Qwen/Qwen3-Embedding-0.6B','revision':'97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3','files':entries}
(MODEL/'asset-manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
import torch,numpy as np
torch.set_num_threads(4)
from moyuan.adapters.qwen3 import Qwen3Embedding
embedding=Qwen3Embedding(MODEL,device='cuda',batch_size=48,cache_entries=0)
v=embedding.encode_documents(['我喜欢喝茶','我喜欢咖啡'])
print(json.dumps({'embedding_smoke_shape':list(v.shape),'norms':np.linalg.norm(v,axis=1).tolist()}),flush=True)
seal=json.loads((ROOT/'runs/sealed/seal.json').read_text(encoding='utf8'))
contexts=json.loads((ROOT/'data/groupassist/dataset/contexts.json').read_text(encoding='utf8'))
fingerprint=hashlib.sha256((PROJECT/'src/moyuan/adapters/qwen3.py').read_bytes()).hexdigest()
cache=ROOT/'runs/evaluation/cache';cache.mkdir(parents=True,exist_ok=True)
for group in seal['groups']['dev']+seal['groups']['train']:
    messages=sorted(contexts[group],key=lambda x:int(x[0]))
    docs=[{'id':f'{group}:{int(m[0])}','text':f'{m[1]}: {m[2]}',
           'metadata':{'turn':int(m[0]),'speaker':m[1]}} for m in messages if str(m[2]).strip()]
    key=hashlib.sha256((json.dumps(docs,ensure_ascii=False)+json.dumps(manifest)+fingerprint).encode()).hexdigest()[:20]
    path=cache/f'group-{group}-{key}.npy'
    if path.exists():continue
    t=time.monotonic();vectors=embedding.encode_documents([x['text'] for x in docs]);np.save(path,vectors)
    print(json.dumps({'indexed_group':group,'messages':len(docs),'seconds':round(time.monotonic()-t,2)}),flush=True)
print('embedding precompute complete',flush=True)
