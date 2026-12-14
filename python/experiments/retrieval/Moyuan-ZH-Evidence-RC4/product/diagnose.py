"""Reproduce the previous omissions, map annotated turns to retained token spans, and isolate score changes."""
import collections,gc,math
from support import *
from shared_eval import local_models,make_index
from moyuan_budget_router import retrieve,rerank
from moyuan_token_memory import score_budget,focused
class Position(int):
    def __new__(cls,token,i):
        value=int.__new__(cls,token);value.position=i;return value

def main():
    data=readzip(TMP/'replay.gz');models=local_models();p=read(RC3/'logs/frozen.json')['policy']
    result=[]
    for r in data['misses']:
        q=r['q'];docs=data['corpus'][q['group']];ix=make_index(docs,models)
        text,base,probes,conf=retrieve(ix,q['query'],permit(q,docs));m=ix.reranker
        raw=[docs[i]['text'] for i in probes];fixed=m.score(text,[ix.rerank_text(i,text) for i in probes])
        cut,tr=score_budget(m,text,raw,conf,p)
        def order(probs):
            return [docs[i]['id'] for i in rerank(base,probes[:len(probs)],probs,.85)]
        full=order(fixed);short=order(cut)
        assert full[:10]==r['fixed'] and short[:10]==r['rc3'],q['id']
        tok=m._tokenizer;enc=tok(raw,add_special_tokens=False,return_offsets_mapping=True,verbose=False)
        qq=tok.encode(text,add_special_tokens=False,truncation=True,max_length=m.max_length//2);wanted=set(qq)
        counts=collections.Counter(k for ids in enc['input_ids'] for k in wanted.intersection(ids))
        weights={k:math.log1p((len(raw)+1)/(1+counts[k])) for k in wanted}
        for lost in r['lost']:
            j=next(i for i,v in enumerate(probes) if docs[v]['id']==lost);ids=enc['input_ids'][j]
            pos=focused([Position(t,i) for i,t in enumerate(ids)],tr['width'],weights,set(zip(qq,qq[1:])),tok.encode('\n',add_special_tokens=False))
            covered={t.position for t in pos if hasattr(t,'position')} if j<len(cut) else set()
            turns=[]
            for dia,parent,(a,b) in r['detail']['turns']:
                if parent!=lost:continue
                relevant={i for i,(l,h) in enumerate(enc['offset_mapping'][j]) if h>a and l<b}
                turns.append({'turn':dia,'gold_tokens':len(relevant),'retained':len(covered&relevant),'utterance_excerpt':raw[j][a:b][:110]})
            counter=None
            if j<len(cut):
                changed=list(cut);changed[j]=fixed[j];counter=order(changed).index(lost)+1
            result.append({'qid':q['id'],'query':q['query'],'record_id':lost,'gold_turns':turns,'probe_slot':j+1,'neural_pairs':len(cut),
               'document_tokens':len(ids),'excerpt_width':tr['width'],'fixed_rank':full.index(lost)+1,'rc3_rank':short.index(lost)+1,
               'fixed_prob':fixed[j],'rc3_prob':cut[j] if j<len(cut) else None,'restore_only_this_score_rank':counter})
        ix.close();gc.collect()
    save(LOG/'misses.json',{'rows':result,'n':len(result),'old_rankings_reproduced':True})
    print([(r['probe_slot'],r['fixed_rank'],r['rc3_rank'],r['restore_only_this_score_rank'],[(x['retained'],x['gold_tokens']) for x in r['gold_turns']]) for r in result],flush=True)
if __name__=='__main__':main()
