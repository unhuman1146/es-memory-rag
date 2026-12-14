"""Validate only installed entry points with the actual host and local models."""
import json
import sys
import tempfile
import time
from pathlib import Path
from shared_eval import LOG, TMP, HOME, POLICY, PREV, read, write, sha
def main():
    for n in list(sys.modules):
        if n=='moyuan' or n.startswith(('moyuan.','moyuan_')):sys.modules.pop(n)
    target=(TMP/'final-installed').resolve();sys.path.insert(0,str(target))
    import moyuan
    import moyuan_chinese
    import moyuan_adaptive_zh as module
    import moyuan_session_router as entry
    import moyuan_route3
    import moyuan_kag_learned
    assert all(target in Path(m.__file__).resolve().parents for m in (moyuan,module,entry,moyuan_route3,moyuan_chinese,moyuan_kag_learned))
    from moyuan import HumanMessage,MemoryService
    from moyuan_kag_learned import KagLearnedFactory
    # The small-pool route must only expand within a visible session.
    docs=[{'text':str(i),'metadata':{'owner':owner,'thread':thread,'session':session}} for i,(owner,thread,session) in enumerate([
        ('A','t','s'),('A','t','s'),('B','t','s'),('A','other','s'),('A','t','later')])]
    assert set(module.expand(docs,[0],[0,1,2,3,4],.4))=={0,1}
    assert module.expand(docs,[0],[0,2,3,4],.4)==[0]
    assert set(module.expand(docs,[1],[1,2,3,4],.4))=={1}
    from types import SimpleNamespace
    import numpy as np
    from moyuan.learned_retrieval import BM25
    tiny_index=SimpleNamespace(documents=[{'text':s} for s in ['2025-05-06 青禾书店','2025-05-07 青禾地图','2025-05-06 地图']])
    tiny_index.bm25=BM25([d['text'] for d in tiny_index.documents])
    for allowed in [[0,1],[0,2],[1]]:
        assert np.allclose(moyuan_route3.lexical_scores(tiny_index,'青禾地图',allowed),tiny_index.bm25.scores('青禾地图',allowed),atol=1e-6)
        assert moyuan_route3.date_matches(tiny_index,allowed,{(2025,5,6)})=={i for i in allowed if i in (0,2)}
    cfg={'embedding_path':str(HOME/'models/Qwen3-Embedding-0.6B'),'reranker_path':str(HOME/'models/Qwen3-Reranker-0.6B'),
         'device':'cuda','policy_path':str(POLICY),'cache_entries':1,'batch_size':32}
    tiny={k:v for k,v in cfg.items() if k!='policy_path'}
    assert type(entry.from_config(tiny)) is KagLearnedFactory and type(entry.from_config(tiny,memory_profile='group_chat')) is KagLearnedFactory
    try:entry.from_config(tiny,memory_profile='invalid')
    except ValueError:pass
    else:raise AssertionError('invalid profile accepted')
    factory=entry.from_config(cfg,memory_profile='personal_timeline')
    assert factory.route_policy==read(LOG/'adaptive-frozen.json')['policy']
    with tempfile.TemporaryDirectory(dir=TMP) as tmp:
        svc=MemoryService(Path(tmp)/'smoke.db',adapter_factory=factory,erasure_backend_id='local:router3')
        def store(k,owner,value,session=''):
            m=HumanMessage(k,'s',owner,'记住：'+value,time.time(),session);svc.ingest(m);svc.drain();return m.key
        def sources(c):
            assert c.count
            with svc.store.engine() as e:
                items=json.loads(e.db.execute('SELECT items FROM my_receipts WHERE id=?',(c.receipt,)).fetchone()[0])
                out=set()
                for i in items:
                    r=e.row(i['id']);assert i['revision']==r['revision'];out.update(json.loads(r['source_ids']))
                return out
        blue=store('a','A','周五把蓝色笔记本寄给青禾书店，因为编辑需要核对草稿。','journal-a')
        other=store('b','B','周五把绿色行李箱寄到机场。','journal-b')
        plain=svc.context('s','A','上次为什么把笔记本寄给书店？',proactive=False)
        assert blue in sources(plain) and other not in sources(plain)
        plain_trace=factory.last_backend.index.last_trace['selected']
        # MemoryService closes the request's shallow index copy; the factory retains the live snapshot.
        projected=next(reversed(factory._snapshots.values())).documents
        assert projected
        assert any(x['metadata'].get('session')=='journal-a' for x in projected) and not any(x['metadata'].get('session')=='journal-b' for x in projected)
        day=store('c','A','2025年6月8日在书店把地图交给编辑。')
        dates=svc.context('s','A','（提问时间：2025-06-30）6月8日我把什么交给了编辑？',proactive=False)
        assert day in sources(dates)
        a=store('d','A','青禾项目的负责人是林岚');b=store('e','A','林岚在杭州工作')
        assert sources(svc.context('s','A','青禾项目的负责人在哪座城市工作？',proactive=False))=={a,b}
        svc.forget('s','A')
        assert not svc.context('s','A','之前在哪里工作？',proactive=False).count
        assert other in sources(svc.context('s','B','上次寄了什么行李？',proactive=False))
    # The stable and new profile backends receive the same authorized English fixture.
    docs=[{'id':str(i),'text':txt,'metadata':{'turn':i,'speaker':'self','chronological':True}} for i,txt in enumerate([
        'Nora moved to York to work in a library.','Sam preferred tea in the evening.','Nora borrowed a history book.',
        'The study group meets on Fridays.','The map is stored in the blue folder.','Tea is in the kitchen.'])]
    control=entry.from_config({**cfg,'cache_entries':0},memory_profile='group_chat')
    assert type(control) is KagLearnedFactory
    control.embedding,control.reranker=factory.embedding,factory.reranker
    queries=['Where did Nora move?','When does the study group meet?','Where is the map stored?','What did Sam prefer?']
    for query in queries:
        results=[]
        for f in (control,factory):
            backend=f._backends(docs)['hybrid'];results.append([r['id'] for r in backend.search(query,limit=4)]);backend.close()
        assert results[0]==results[1]
    # Replay four prior, real, anonymized Chinese groups locally with their original cutoff.
    import importlib.util
    normalizer=HOME/'moyuan-2.4.3/tools/benchmark_memory.py'
    assert sha(normalizer)==read(PREV/'logs/group-plan.json')['normalizer']
    prior_paths=sys.path[:]
    try:
        spec=importlib.util.spec_from_file_location('public_group_normalizer',normalizer)
        norm=importlib.util.module_from_spec(spec);spec.loader.exec_module(norm)
    finally:sys.path[:]=prior_paths
    qmap={q['id']:q for q in read(HOME/'runs/sealed/test.queries.json')}
    contexts=read(HOME/'data/groupassist/dataset/contexts.json')
    same_environment=KagLearnedFactory(control.embedding,control.reranker,configuration=control.configuration,cache_entries=0)
    seen=set();archived_matches=0
    for row in read(PREV/'logs/profiles-verified.json')['rankings']:
        q=qmap[row['id']];g=q['group']
        if g in seen:continue
        permitted=[d for d in norm.citation_documents(g,contexts[g]) if d['metadata']['turn']<q['cutoff']]
        backend=control._backends(permitted)['hybrid']
        actual=[d['id'] for d in backend.search(q['query'],limit=10)];backend.close()
        original=same_environment._backends(permitted)['hybrid']
        expected=[d['id'] for d in original.search(q['query'],limit=10)];original.close()
        assert actual==expected
        archived_matches+=int(actual==row['ids'])
        seen.add(g)
        if len(seen)==4:break
    assert len(seen)==4
    factory.close();control.close();same_environment.close()
    write(LOG/'service.json',{'installed_modules':True,'general_group_original':True,'chinese_route':plain_trace,
        'dated_receipt':True,'two_hop_kag':True,'owner_scope_and_erasure':True,'english_equal':len(queries),
        'public_chinese_group_regressions_exact':len(seen),'matches_archived_group_rankings':archived_matches,
        'scope_cache_and_neighbors':True,'live_projection_has_host_session':True})
if __name__=='__main__':main()

