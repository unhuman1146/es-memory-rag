"""Rehydrate the known failures before training. Reproduce both reference arms on original indexes."""
from data8 import *
import gc
from shared_eval import local_models,make_index
import moyuan_order_memory as prev
def main():
    p=read(RC7/'logs/selected.json')['policy'];missing=targets()
    old=readzip(RC7/'logs/rankings.gz');allgold=readzip(RC7/'logs/gold.gz')
    sent={r['id']:r['evidence'] for r in read(RC7/'logs/guards.json')}
    corp=read(SEAL/'corpora.json');qs={q['id']:q for st in ('dev','test') for q in read(SEAL/f'{st}_zh.queries.json')}
    gold={**read(SEAL/'dev_zh.gold.json'),**read(SEAL/'test_zh.gold.json')}
    d,q,detail=src.locomo();corp.update(d);qs.update(q);gold.update({k:v['gold'] for k,v in detail.items()})
    lme=src.fetch(src.LME_URL,src.LME_HASH,203747989);oldmap={r['id']:r for r in old if r['kind']=='undated' and r['source'] in ('life','locomo','longmem')}
    for v in lme:
        if 'lme-'+v['question_id'] in oldmap:
            d,q,gg=long_case(v);corp[q['id']]=d;qs[q['id']]=q;gold[q['id']]=gg
    del lme;gc.collect()
    assert all(set(gold[k])==set(allgold[k]) for k in oldmap)
    model=local_models();cases=[];diagnoses=[]
    groups={qs[k]['group'] for k in {*oldmap,*sent,*missing}}
    ordered=sorted(groups,key=lambda g:(not any(qs[k]['group']==g for k in missing),not g.startswith('locomo'),g))
    for g in ordered:
        cache=TMP/('old-'+digest(g)[:16]+'.gz')
        if cache.exists():
            part=readzip(cache);cases.extend(part['cases']);diagnoses.extend(part['diagnoses']);continue
        first=len(cases);start=len(diagnoses)
        ix=make_index(corp[g],model)
        for i in range(len(ix.documents)):ix.rerank_text(i,'')
        prev.previous.previous.cache_documents(ix)
        docnumber={d['id']:i+1 for i,d in enumerate(ix.documents)}
        for k in sorted((k for k in {*oldmap,*sent,*missing} if qs[k]['group']==g),key=lambda k:(k not in missing,k)):
            q=qs[k];scope=permit(q,ix.documents);text,base,probes,cf=prev.retrieve(ix,q['query'],scope)
            raw=[prev.source_text(ix.documents[i]['text']) for i in probes];refs=[ix.rerank_text(i,text) for i in probes]
            ids=[i+1 for i in probes];b=[i+1 for i in base if i in probes]
            def names(numbers):return [ix.documents[i-1]['id'] for i in numbers]
            kind=prev.previous.previous.dialogue_kind(raw,text);label=kind
            if kind=='record' and sum(bool(prev.previous.ISO.match(x)) for x in raw)*2>=len(probes):
                scores,tr=prev.passages(model[1],text,refs,p['records'],ix);label='dated_records';weight=p['records']['select']
                sel=prev.evidence_order(b,ids,scores,weight,p['records'].get('select_scale','rank'))
                ranked=prev.head_order(sel,prev.evidence_order(b,ids,scores,p['records']['order'],p['records']['scale']))
            else:
                scores,weight,_=prev.prior_scores(ix,text,probes,raw,kind,cf)
                sel=prev.rerank(b,ids[:len(scores)],scores,weight);ranked=sel;tr={}
            second=[];ctxids=[]
            if label!='dated_records' and kind!='roles' and prev.dialogue(raw):
                label='dialogue_order';ctxids=sel[:10];cfg=p['dialogue'];second,tr=prev.passages(model[1],text,[refs[ids.index(i)] for i in ctxids],cfg,ix)
                sec=prev.evidence_order(b,ctxids,second,cfg['order'],cfg['scale']);a={i:j for j,i in enumerate(sec)};bb={i:j for j,i in enumerate(sel)}
                ranked=prev.head_order(sel,sorted(ctxids,key=lambda i:-(cfg['context']/(4+a[i])+(1-cfg['context'])/(4+bb[i]))))
            fixed=model[1].score(text,refs);fixedrank=prev.rerank(b,ids,fixed,.85)
            if k in oldmap:
                assert names(ranked[:10])==oldmap[k]['token']['ids'] and names(fixedrank[:10])==oldmap[k]['pool16']['ids'],(k,names(ranked[:10]),oldmap[k]['token']['ids'],names(fixedrank[:10]),oldmap[k]['pool16']['ids'])
            if k in sent:assert sent[k] in names(ranked[:10])
            row=dict(id=k,group=g,query=text,kind=label,ids=ids,base=b,docids=names(ids),raw=raw,refs=refs,scores=scores,weight=weight,selection=sel,order=ranked,second=second,context_ids=ctxids,conf=cf,fixed=fixed,fixed_order=fixedrank,gold=[docnumber[e] for e in gold[k]],guard=docnumber.get(sent.get(k)),missing=docnumber.get(missing.get(k)),development=k in oldmap)
            cases.append(row)
            if k in missing:
                e=docnumber[missing[k]];j=ids.index(e);swap=list(scores);swap[j]=fixed[j]
                def rank(vals,w):return prev.rerank(b,ids[:len(vals)],vals,w).index(e)+1
                item=dict(id=k,query=text,evidence=missing[k],kind=label,rc7=ranked.index(e)+1,selection=sel.index(e)+1,fixed=fixedrank.index(e)+1,pool=j+1,raw=raw[j],fixed_view=refs[j],rc7_score=scores[j],fixed_score=fixed[j],swap_one=rank(swap,weight),weight_only=rank(scores,.85),all_full_same_weight=rank(fixed,weight),width=tr.get('width'),base=b.index(e)+1)
                diagnoses.append(item);print('case',k,item['rc7'],item['fixed'],item['swap_one'],item['weight_only'],flush=True)
                if len(diagnoses)==3:
                    if (LOG/'diagnosis.json').exists():assert diagnoses==read(LOG/'diagnosis.json')
                    else:save(LOG/'diagnosis.json',diagnoses)
        save(cache,{'cases':cases[first:],'diagnoses':diagnoses[start:]})
        ix.close();gc.collect()
        if not g.startswith('lme-') or len(cases)%12==0:print('collected',len(cases),g,flush=True)
    save(TMP/'training.gz',cases);print('done',len(cases),flush=True)
if __name__=='__main__':main()

