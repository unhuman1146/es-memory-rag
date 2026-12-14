"""Local incremental-write timing, first REALTALK history, source-faithful turn text."""
import csv
import json
import os
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
os.environ.update(HF_HOME=str(ROOT/'hf'), HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from moyuan.adapters.chat_path import estimate_tokens
import pager_v3


def main():
    torch.set_num_threads(2)
    source = json.loads((ROOT/'data/realtalk10.json').read_text(encoding='utf8'))[0]
    rows = [dict(id=t['dia_id'], date=s['date'], who=t['speaker'], text=t['text'])
            for s in source['sessions'] for t in s['turns']]
    size = next(i for i in range(1,len(rows)-8) if estimate_tokens(pager_v3.render(rows[:i])) >= 4200)
    start = perf_counter()
    model = SentenceTransformer('BAAI/bge-m3',device='cpu',local_files_only=True)
    model.max_seq_length = 512
    load_s = perf_counter()-start
    def encode(texts):
        return model.encode(texts,batch_size=8,normalize_embeddings=True,show_progress_bar=False)
    def line(row):
        return f"{row['who']}: {row['text']}"
    history = rows[:size].copy()
    start = perf_counter()
    index = encode([line(row) for row in history])
    initial = perf_counter()-start
    out = []
    for step,row in enumerate(rows[size:size+8],1):
        start = perf_counter()
        history.append(row)
        append_ms = (perf_counter()-start)*1000
        start = perf_counter()
        vector = encode([line(row)])
        elapsed = (perf_counter()-start)*1000
        start = perf_counter()
        index = np.concatenate([index,vector],axis=0)
        insert_ms = (perf_counter()-start)*1000
        assert index.shape[0] == len(history) == size+step
        np.testing.assert_array_equal(index[-1],vector[0])
        qv = encode([source['qa'][step-1]['question']])[0]
        context, info = pager_v3.page(history,index,qv,4000)
        assert info['kept'] + info['evicted'] == len(history)
        out.append(dict(step=step,new_id=row['id'],history_size=len(history),index_size=len(index),
                        load_s=load_s,initial_turns=size,initial_encode_s=initial,
                        append_ms=append_ms,embed_new_ms=elapsed,index_insert_ms=insert_ms,
                        kept=info['kept'],context_tokens=estimate_tokens(context)))
    with (ROOT/'reports/realtalk-incremental-write.csv').open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    print(f'{size} initial turns, {len(out)} successful updates; model load {load_s:.2f}s; initial encode {initial:.2f}s; '
          f'mean embed new {np.mean([r["embed_new_ms"] for r in out]):.1f}ms; '
          f'mean append-vector {np.mean([r["index_insert_ms"] for r in out]):.3f}ms')


if __name__ == '__main__':
    main()
