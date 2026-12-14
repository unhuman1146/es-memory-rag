"""Replay the original twelve misses with the final installed candidate."""
import sys
from pathlib import Path
from shared_eval import ROOT,LOG,TMP,SEAL,PREV,read,sha,write,local_models,make_index
def main():
    for name in list(sys.modules):
        if name=='moyuan' or name.startswith(('moyuan.','moyuan_')):sys.modules.pop(name)
    target=(TMP/'final-installed').resolve();sys.path.insert(0,str(target))
    import moyuan_adaptive_zh as router
    from moyuan_adaptive_zh_policy import POLICY
    assert target in Path(router.__file__).resolve().parents
    initial=read(LOG/'diagnosis.json');gold=read(SEAL/'test_zh.gold.json');models=local_models()
    corpus=read(SEAL/'corpora.json');qs={q['id']:q for q in read(SEAL/'test_zh.queries.json')}
    output=[]
    for g in sorted({r['group'] for r in initial}):
        docs=corpus[g];index=make_index(docs,models)
        for r in initial:
            if r['group']!=g:continue
            q=qs[r['id']];allowed=[i for i,d in enumerate(docs) if d['metadata']['turn']<q['cutoff'] and d['metadata'].get('owner',g)==g]
            got=router.adaptive_search(index,q['query'],allowed=allowed,policy=POLICY)
            ids=[d['id'] for d in got];assert set(ids)<={docs[i]['id'] for i in allowed}
            out={'id':r['id'],'before_position':r['best_fused_rank'],'after_position':next((j+1 for j,i in enumerate(ids) if i in gold[r['id']]),None),
                 'after_route':index.last_trace['selected'],'prior_fixed16_hit':r['fixed16_top10_hit']}
            output.append(out)
        print('miss replay',len(output),flush=True);index.close()
    assert len(output)==12
    write(LOG/'miss-replay.json',{'n':12,'recovered':sum(bool(r['after_position']) for r in output),'rows':output})
if __name__=='__main__':main()

