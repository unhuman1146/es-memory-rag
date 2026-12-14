"""Verify the frozen candidate through the public search path, including all 176 historical LongMemEval cases."""
from data8 import *
from shared_eval import make_index,local_models,quality
import gc,numpy as np
def main():
    history={}
    for root in (RC5,RC6,RC7):
        gold=readzip(root/'logs/gold.gz')
        for r in readzip(root/'logs/rankings.gz'):
            if r['source']=='longmem':history[r['id']]=(r['token']['ids'],r['pool16']['ids'],gold[r['id']],root.name)
    public=src.fetch(src.LME_URL,src.LME_HASH,203747989)
    samples=[v for v in public if 'lme-'+v['question_id'] in history];del public;gc.collect()
    corpus,questions,_=src.locomo();corpus.update(read(SEAL/'corpora.json'));questions.update({q['id']:q for st in ('dev','test') for q in read(SEAL/f'{st}_zh.queries.json')})
    while not (LOG/'selected.json').exists():time.sleep(2)
    import moyuan_conditional_memory as m
    fit=read(LOG/'selected.json');policy=fit['policy'];assert fit['module']==sha(ROOT/'product/moyuan_conditional_memory.py')
    mdl=local_models();want=targets();previous={r['id']:r for r in read(RC7/'logs/guards.json')}
    cases={k:r['evidence'] for k,r in previous.items()};cases.update({k:e for k,e in want.items() if k in questions})
    historical=[r for r in readzip(RC7/'logs/rankings.gz') if r['source']=='locomo']
    g7=readzip(RC7/'logs/gold.gz');byid={r['id']:r for r in historical}
    replay=[];loc=[]
    keys=set(cases)|set(byid)
    reference=TMP/'development-replay.gz'
    if reference.exists():
        cache=readzip(reference)
        assert cache['module']==fit['module'] and all(cache['policy'][a]==policy[a] for a in ('records','dialogue'))
        replay=cache['cases'];loc=cache['locomo']
        assert {r['id'] for r in replay}==set(cases) and {r['id'] for r in loc}==set(byid)
        assert all(r['trace']['kind']=='dialogue_order' for r in loc)
    else:
        for g in sorted({questions[k]['group'] for k in keys}):
            ix=make_index(corpus[g],mdl);m.prior.previous.previous.cache_documents(ix)
            for k in sorted(k for k in keys if questions[k]['group']==g):
                q=questions[k];got=[v['id'] for v in m.search(ix,q['query'],allowed=permit(q,ix.documents),policy=policy)]
                if k in cases:
                    e=cases[k];replay.append(dict(id=k,evidence=e,rank=got.index(e)+1 if e in got else None,previous=previous[k]['rank'] if k in previous else None))
                if k in byid:
                    r=byid[k];loc.append(dict(id=k,group=g,ids=got,rc8=quality(got,g7[k]),rc7=quality(r['token']['ids'],g7[k]),rc6=quality(r['rc6']['ids'],g7[k]),trace=dict(ix.last_trace)))
            ix.close();gc.collect()
        save(reference,{'module':fit['module'],'policy':policy,'cases':replay,'locomo':loc})
    locpath=LOG/'locomo-replay.gz'
    if locpath.exists():assert readzip(locpath)==loc
    else:save(locpath,loc)
    prefix='historic-'+fingerprint(policy)[:20]+'-';checkpoints=sorted(TMP.glob(prefix+'*.gz'))
    out=readzip(checkpoints[-1]) if checkpoints else [];done={r['id'] for r in out}
    for v in sorted(samples,key=lambda v:('lme-'+v['question_id'] not in want,v['question_id'])):
        ds,q,gg=long_case(v);k=q['id'];old,fixed,gold,source=history[k];assert set(gg)==set(gold)
        if k in done:continue
        ix=make_index(ds,mdl);m.prior.previous.previous.cache_documents(ix)
        got=[d['id'] for d in m.search(ix,q['query'],allowed=permit(q,ds),policy=policy)]
        if k in want:
            e=want[k];replay.append(dict(id=k,evidence=e,rank=got.index(e)+1 if e in got else None,previous=None))
            if (LOG/'guards.json').exists():assert read(LOG/'guards.json')==replay
            else:save(LOG/'guards.json',replay)
            print('guard ranks',[r['rank'] for r in replay],flush=True)
        out.append(dict(id=k,source=source,ids=got,same=got==old,rc8=quality(got,gold),previous=quality(old,gold),fixed=quality(fixed,gold)))
        ix.close();gc.collect()
        if len(out)%12==0:save(TMP/(prefix+f'{len(out):04}.gz'),out)
        if len(out)%24==0:print('past LME',len(out),flush=True)
    if len(replay)<15 and (LOG/'guards.json').exists():replay=read(LOG/'guards.json')
    assert len(out)==176 and len(replay)==15
    save(LOG/'longmem-replay.gz',out)
    means=lambda items,arms:{a:np.mean([r[a] for r in items],axis=0).tolist() for a in arms}
    summary={'utc':time.time(),'policy':sha(LOG/'selected.json'),'longmem':means(out,['rc8','previous','fixed']),'longmem_prior120':means([r for r in out if r['source']!=RC7.name],['rc8','previous','fixed']),
             'longmem_count':len(out),'longmem_equal':sum(r['same'] for r in out),'locomo':means(loc,['rc8','rc7','rc6']),'locomo_count':len(loc),'recovered':sum(v['rank'] is not None for v in replay if v['id'] in want),'guards':sum(v['rank'] is not None for v in replay if v['id'] in previous)}
    save(LOG/'regression.json',summary);print('old regression',summary,flush=True)
if __name__=='__main__':main()
