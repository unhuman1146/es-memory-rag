"""Reconstruct exact RC6 excerpts in historical gap cases using the same local tokenizer."""
from env7 import *
import collections,math
from transformers import AutoTokenizer
from moyuan.adapters.qwen3 import Qwen3Reranker
from moyuan_token_memory import allocate,focused
import moyuan_record_memory as rc
def main():
    ds={r['id']:r for r in readzip(TMP/'development.gz')};records=readzip(LOG/'case-review.gz')
    model=Qwen3Reranker(HOME/'models/Qwen3-Reranker-0.6B',batch_size=32)
    tok=AutoTokenizer.from_pretrained(str(model.path),local_files_only=True,trust_remote_code=False,padding_side='left');enc=lambda t:tok.encode(t,add_special_tokens=False)
    prefix=enc('<|im_start|>system\nDetermine whether the Document satisfies the Query and Instruct. Respond with only "yes" or "no".<|im_end|>\n<|im_start|>user\n')
    suffix=enc('<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')
    sep=enc('\n')
    for rec in records:
        r=ds[rec['id']];q=r['query'];j=r['ids'].index(rec['evidence'])
        head=prefix+tok.encode(f'<Instruct>: {model.instruction}\n<Query>: {q}',add_special_tokens=False,truncation=True,max_length=model.max_length//2)+enc('\n<Document>: ')
        dated=r['kind']=='dated_records'
        docs=r['refs'] if dated else [rc.previous.attributed(v,q) for v in r['raw']]
        tokens=[enc(d) for d in docs];qt=tok.encode(q,add_special_tokens=False,truncation=True,max_length=model.max_length//2)
        counts=collections.Counter(x for d in tokens for x in set(qt).intersection(d));w={x:math.log1p((len(tokens)+1)/(counts[x]+1)) for x in qt}
        if dated:width=rec['excerpt_width'];n=16
        else:
            n,width,_=allocate(list(map(len,tokens)),len(head)+len(suffix),model.max_length,32,{'easy_tokens':2500,'hard_tokens':2880,'width':200,'minimum':44},r['conf'])
        assert j<n and rec['scored'];d=tokens[j];maximum=model.max_length-len(head)-len(suffix)
        if dated:piece=d[:maximum] if width>=maximum or len(d)<=width else rc.previous.fast_focused(d,width,w,set(zip(qt,qt[1:])),sep)
        else:piece=focused(d,width,w,set(zip(qt,qt[1:])),sep)
        fixed=enc(r['refs'][j])[:maximum];excerpt=tok.decode(piece)
        rec.update(rc6_excerpt=excerpt,rc6_excerpt_tokens=len(piece),fixed_view=tok.decode(fixed),fixed_tokens=len(fixed),
                   retained_full_turns=sum(t['text'] in excerpt for t in rec['annotated_turns']),base_position=r['base'].index(rec['evidence'])+1 if rec['evidence'] in r['base'] else None)
    save(LOG/'review-with-views.gz',records)
    print('verified excerpts',len(records),flush=True)
if __name__=='__main__':main()

