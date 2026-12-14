"""Reproduce both original arms on the original questions and expose per-evidence rank changes."""
from env7 import *
import collections,gc
import moyuan_record_memory as rc
from shared_eval import local_models,make_index
def main():
    old=readzip(RC6/'logs/rankings.gz');gold=readzip(RC6/'logs/gold.gz')
    assert sha(RC6/'logs/rankings.gz')==read(RC6/'logs/committed.json')['sha']
    named={r['id']:r['evidence'] for r in read(RC6/'logs/named-replay.json')}
    life={r['id']:r['evidence'] for r in read(RC6/'logs/life-replay.json')}
    ds,qs,detail=src.locomo()
    ds.update(read(SEAL/'corpora.json'));qs.update({q['id']:q for q in read(SEAL/'test_zh.queries.json')})
    rows={r['id']:r for r in old if r['source'] in ('life','locomo') and r['kind']=='undated'}
    symptoms=[]
    for k,r in rows.items():
        fixed=r['pool16']['ids'];current=r['token']['ids']
        for e in gold[k]:
            if e in current and e in fixed and current.index(e)>fixed.index(e):
                symptoms.append({'id':k,'source':r['source'],'query':qs[k]['query'],'evidence':e,'rc6_rank':current.index(e)+1,'fixed_rank':fixed.index(e)+1})
    save(LOG/'rank-gaps.json',symptoms);print('old rank gaps',collections.Counter((u['source']) for u in symptoms),flush=True)
    for k in [*life,*named]:rows.setdefault(k,None)
    mdl=local_models();p=read(RC6/'logs/locked.json')['policy'];allcases=[];review=[]
    for g in sorted({qs[k]['group'] for k in rows}):
        ix=make_index(ds[g],mdl);rc.previous.cache_documents(ix)
        for k in (k for k in rows if qs[k]['group']==g):
            q=qs[k];scope=permit(q,ix.documents)
            text,base,pr,conf=rc.retrieve(ix,q['query'],scope)
            raw=[ix.documents[i]['text'] for i in pr];refs=[ix.rerank_text(i,text) for i in pr]
            ids=[ix.documents[i]['id'] for i in pr];fixed_scores=mdl[1].score(text,refs)
            fixed=rc.rerank(base,pr,fixed_scores,.85);og=rc.rerank;cap=[]
            def capture(base,probes,scores,weight):
                cap.append((probes,list(scores),weight));return og(base,probes,scores,weight)
            rc.rerank=capture
            try:orig,tr=rc.ranked(ix,q['query'],scope,p)
            finally:rc.rerank=og
            probes,scores,w=cap[0];oid=[ix.documents[i]['id'] for i in orig[:10]];fid=[ix.documents[i]['id'] for i in fixed[:10]]
            if rows[k]:
                assert rows[k]['token']['ids']==oid and rows[k]['pool16']['ids']==fid,k
            gg=gold.get(k,[life.get(k,named.get(k))])
            case={'id':k,'query':text,'group':g,'kind':tr['kind'],'source':'life' if g.startswith('lifebench') else 'locomo','scope':len(scope),'ids':ids,'base':[ix.documents[i]['id'] for i in base if i in pr],'raw':raw,'refs':refs,'fixed_scores':fixed_scores,'rc6_scores':scores,'weight':w,'conf':conf,'gold':gg,'rc6':oid,'fixed':fid,'guard':life.get(k,named.get(k)),'development':bool(rows[k])}
            allcases.append(case)
            for v in (v for v in symptoms if v['id']==k):
                j=ids.index(v['evidence']);tag=pr[j];new=list(scores);n=len(scores)
                if j<n:new[j]=fixed_scores[j]
                swap=og(base,pr[:n],new,w);ww=og(base,pr[:n],scores,.85);full=og(base,pr,fixed_scores,w)
                view=rc.previous.attributed(raw[j],text) if tr['kind']=='named' else refs[j]
                expanded=[{'speaker_turn':d,'text':raw[j][span[0]:span[1]]} for d,doc,span in detail.get(k,{}).get('turns',[]) if doc==v['evidence']]
                review.append(dict(v,kind=tr['kind'],pool=j+1,scored=j<n,neural_rank=sorted(range(n),key=lambda a:-scores[a]).index(j)+1 if j<n else None,
                    fixed_neural_rank=sorted(range(len(pr)),key=lambda a:-fixed_scores[a]).index(j)+1,swap_one=swap.index(tag)+1,weight_only=ww.index(tag)+1,
                    all_full_same_weight=full.index(tag)+1,rc6_score=scores[j] if j<n else None,fixed_score=fixed_scores[j],excerpt_width=tr.get('width'),record=raw[j],speaker_view=view if tr['kind']=='named' else None,annotated_turns=expanded))
        ix.close();gc.collect();print('review',g,len(allcases),len(review),flush=True)
    assert len(symptoms)==len(review)
    save(TMP/'development.gz',allcases);save(LOG/'case-review.gz',review)
if __name__=='__main__':main()

