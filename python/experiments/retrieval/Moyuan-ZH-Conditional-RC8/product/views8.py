"""Reconstruct the old scored token windows for the three diagnosed records."""
from env8 import *
import collections,math
from transformers import AutoTokenizer
from moyuan.adapters.qwen3 import Qwen3Reranker
import moyuan_order_memory as rc
from moyuan_evidence_memory import SPEAKER
def main():
    cases={r['id']:r for path in TMP.glob('old-*.gz') for r in readzip(path)['cases'] if r['missing']}
    rows=read(LOG/'diagnosis.json');assert len(cases)==len(rows)==3
    model=Qwen3Reranker(HOME/'models/Qwen3-Reranker-0.6B',batch_size=32)
    tok=AutoTokenizer.from_pretrained(str(model.path),local_files_only=True,trust_remote_code=False,padding_side='left');enc=lambda t:tok.encode(t,add_special_tokens=False,verbose=False)
    prefix=enc('<|im_start|>system\nDetermine whether the Document satisfies the Query and Instruct. Respond with only "yes" or "no".<|im_end|>\n<|im_start|>user\n')
    suff=enc('<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n');sep=enc('\n')
    for row in rows:
        r=cases[row['id']];j=r['ids'].index(r['missing']);q=r['query']
        qt=enc(q)[:model.max_length//2];head=prefix+enc(f'<Instruct>: {model.instruction}\n<Query>: {q}')[:model.max_length//2]+enc('\n<Document>: ')
        maximum=model.max_length-len(head)-len(suff)
        datum=r['refs'] if r['kind']=='dated_records' else r['raw']
        ds=[enc(t) for t in datum];counts=collections.Counter(i for d in ds for i in set(qt).intersection(d));weights={i:math.log1p((len(ds)+1)/(1+counts[i])) for i in qt}
        pairs=set(zip(qt,qt[1:]));d=ds[j]
        if r['kind']=='dated_records':
            width=row['width']
            if len(d)<=width:piece=d;method='whole'
            else:
                left=(width-len(sep))//3;right=width-len(sep)-left;edge=d[:left]+sep+d[-right:];focus=rc.previous.previous.fast_focused(d,width,weights,pairs,sep)
                use=rc.salient_interior(edge,focus,weights,pairs)>2.5
                piece=focus if use else edge;method='query_window' if use else 'edges'
        else:
            dialog=sum(len({m[1].strip() for m in SPEAKER.finditer(v)})>=2 for v in datum)*2>=len(datum)
            budget=(3472 if dialog else 2480)-(320 if r['conf']>=.70 else 0)
            width=rc.previous.previous.choose_width(list(map(len,ds)),min(352,maximum),budget,len(head),len(suff),32)
            assert width and width>=28
            piece=rc.previous.previous.fast_focused(d,width,weights,pairs,sep);method='role_window'
        fixed=enc(r['refs'][j])[:maximum]
        row.update(rc7_excerpt=tok.decode(piece),fixed_excerpt=tok.decode(fixed),rc7_tokens=len(piece),fixed_tokens=len(fixed),raw_tokens=len(d),view=method)
    save(LOG/'case-views.json',rows);print([(r['view'],r['rc7_tokens'],r['fixed_tokens']) for r in rows])
if __name__=='__main__':main()

