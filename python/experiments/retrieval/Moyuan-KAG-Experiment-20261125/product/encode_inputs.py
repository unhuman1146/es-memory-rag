from experiment_common import BASE, HOME, LOG, SEAL, TMP, environment, read, sample, sha, write
environment()
import torch
import numpy as np
from moyuan.adapters.qwen3 import Qwen3Embedding
def main():
    protocol=read(SEAL/'seal.json')
    for file in ('corpora.json','test_zh.queries.json','test_en.queries.json'):
        assert sha(SEAL/file)==protocol['files'][file]
    for name in ('Qwen3-Embedding-0.6B','Qwen3-Reranker-0.6B'):
        folder=HOME/'models'/name
        for f,meta in read(folder/'asset-manifest.json')['files'].items():
            assert sha(folder/f)==meta['sha256']
    docs=read(SEAL/'corpora.json')
    torch.set_num_threads(4)
    enc=Qwen3Embedding(HOME/'models/Qwen3-Embedding-0.6B',device='cuda',batch_size=32,cache_entries=0)
    report={}
    for group,items in sample().items():
        rows=docs[group]
        path=TMP/(group+'.npy')
        # Every input uses the same per-document encoder and deterministic length packing.
        order=sorted(range(len(rows)),key=lambda i:(len(rows[i]['text']),i))
        matrix=np.empty((len(rows),1024),dtype=np.float32)
        for off in range(0,len(order),256):
            subset=order[off:off+256]
            matrix[subset]=enc.encode_documents([rows[i]['text'] for i in subset])
        assert np.isfinite(matrix).all()
        np.save(path,matrix,allow_pickle=False)
        report[group]={'documents':len(rows),'vector_sha256':sha(path)}
        print(group,len(rows),flush=True)
    write(LOG/'embeddings.json',report)
if __name__=='__main__':main()

