"""Reproduce RC5 and the same-pool fixed control, inspect every missed LifeBench evidence record."""
import collections,gc,math
from env6 import *
from shared_eval import make_index,local_models
from moyuan_token_memory import focused
import moyuan_attributed_memory as old
def main():
    inputs=read(SEAL/'corpora.json');questions={q['id']:q for q in read(SEAL/'test_zh.queries.json')}
    rows=readzip(RC5/'logs/rankings.gz');golds=readzip(RC5/'logs/gold.gz');p=read(RC5/'logs/locked.json')['policy']
    assert sha(RC5/'logs/rankings.gz')==read(RC5/'logs/committed.json')['sha']
    items=[r for r in rows if r['source']=='life' and r['kind']=='undated']
    misses={r['id']:set(golds[r['id']])&(set(r['pool16']['ids'])-set(r['token']['ids'])) for r in items}
    assert sum(map(len,misses.values()))==8
    model=local_models();diag=[];cases=[]
    for group in sorted({r['group'] for r in items},key=lambda g:(not any(misses[r['id']] for r in items if r['group']==g),g)):
        ix=make_index(inputs[group],model)
        for r in sorted((r for r in items if r['group']==group),key=lambda r:not misses[r['id']]):
            q=questions[r['id']];text,base,probes,conf=old.retrieve(ix,q['query'],permit(q,ix.documents))
            raw=[ix.documents[i]['text'] for i in probes];refs=[ix.rerank_text(i,text) for i in probes]
            kind=old.dialogue_kind(raw,text);ids=[ix.documents[i]['id'] for i in probes];b=[ix.documents[i]['id'] for i in base if i in probes];m=ix.reranker
            full=m.score(text,refs);by=lambda ranked:[ix.documents[i]['id'] for i in ranked]
            fixed=by(old.rerank(base,probes,full,.85));assert fixed[:10]==r['pool16']['ids']
            cases.append({'id':q['id'],'group':group,'query':text,'original_query':q['query'],'kind':kind,'conf':conf,'probes':ids,'base':b,'raw':raw,'refs':refs,'fixed_scores':full,'gold':golds[q['id']],'rc5':r['token']['ids'],'fixed':fixed[:10],'fetch_ms':r['token']['retrieve_ms']})
            if not misses[q['id']]:continue
            assert kind=='record'
            short,tr=old.score_budget(m,text,raw,conf,{'easy_tokens':p['easy'],'hard_tokens':p['hard'],'width':192,'minimum':36})
            def order(vals,w):return by(old.rerank(base,probes[:len(vals)],vals,w))
            orig=order(short,p['weight']);assert orig[:10]==r['token']['ids']
            tok=m._tokenizer;qt=tok.encode(text,add_special_tokens=False,truncation=True,max_length=m.max_length//2);wanted=set(qt)
            pp=tok(raw,add_special_tokens=False,padding=False,truncation=False,verbose=False)['input_ids'];counts=collections.Counter(t for row in pp for t in wanted.intersection(row))
            w={t:math.log1p((len(raw)+1)/(1+counts[t])) for t in wanted}
            for lost in sorted(misses[q['id']]):
                j=ids.index(lost);view=focused(pp[j],tr['width'],w,set(zip(qt,qt[1:])),tok.encode('\n',add_special_tokens=False)) if j<len(short) else []
                counter=list(short)
                if j<len(short):counter[j]=full[j]
                diag.append({'id':q['id'],'question':text,'group':group,'evidence':lost,'pool_position':j+1,'pairs':len(short),
                    'fixed_rank':fixed.index(lost)+1,'rc5_rank':orig.index(lost)+1,'raw_tokens':len(pp[j]),'view_tokens':len(view),'excerpt':tok.decode(view),'record':raw[j],
                    'fixed_score':full[j],'rc5_score':short[j] if j<len(short) else None,
                    'swap_only_score_rank':order(counter,p['weight']).index(lost)+1 if j<len(short) else None,
                    'swap_only_weight_rank':order(short,.85).index(lost)+1,'full_with_old_weight_rank':order(full,p['weight']).index(lost)+1})
        ix.close();gc.collect();print('replayed',group,len(cases),'misses',len(diag),flush=True)
    assert len(diag)==8 and len(cases)==96
    save(LOG/'diagnosis.json',diag);save(TMP/'old-candidates.gz',cases)
    print('complete',[(r['pool_position'],r['fixed_rank'],r['rc5_rank'],r['raw_tokens'],r['view_tokens']) for r in diag],flush=True)
if __name__=='__main__':main()
