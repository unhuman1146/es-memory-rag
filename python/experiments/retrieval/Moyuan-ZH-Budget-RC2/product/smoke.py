"""Exercise the installed interface with the real host, models and receipt store."""
import json
from pathlib import Path
import sys
import tempfile
import time
from data import TMP,LOG,PREV,read,save,sha
from shared_eval import HOME,POLICY

def main():
    for n in list(sys.modules):
        if n=='moyuan' or n.startswith(('moyuan.','moyuan_')):sys.modules.pop(n)
    target=(TMP/'installed').resolve()
    sys.path.insert(0,str(target))
    import moyuan
    import moyuan_budget_router as mod
    import moyuan_session_router as rc1
    from moyuan import MemoryService,HumanMessage
    from moyuan_kag_learned import KagLearnedFactory
    from moyuan_budget_policy import POLICY as config_policy
    import moyuan_budget_memory
    from moyuan_budget_memory import from_config
    assert all(target in Path(m.__file__).resolve().parents for m in (moyuan,mod,rc1,moyuan_budget_memory))
    assert read(LOG/'frozen.json')['policy']==config_policy
    cfg={'embedding_path':str(HOME/'models/Qwen3-Embedding-0.6B'),'reranker_path':str(HOME/'models/Qwen3-Reranker-0.6B'),
         'policy_path':str(POLICY),'cache_entries':1,'batch_size':32,'device':'cuda'}
    assert type(from_config(cfg)) is KagLearnedFactory and type(from_config(cfg,memory_profile='group_chat')) is KagLearnedFactory
    try:from_config({},memory_profile='personal_timeline')
    except ValueError as e:assert 'policy_path' in str(e)
    else:raise AssertionError('missing expert policy accepted')
    try:from_config(cfg,memory_profile='incorrect')
    except ValueError:pass
    else:raise AssertionError('unknown profile accepted')
    factory=from_config(cfg,memory_profile='personal_timeline')
    for n,c in [(4,1),(8,(config_policy['easy']+config_policy['medium'])/2),(16,0)]:
        assert mod.budget(c,config_policy)==n
    assert mod.rerank([4,5,6,7],[5,7],[1.0,0.0],1.)==[5,7,4,6]
    for scores in ([float('nan')],[],[1.4]):
        try:mod.rerank([4],[4],scores,1)
        except ValueError:pass
        else:raise AssertionError('invalid scores accepted')
    with tempfile.TemporaryDirectory(dir=TMP) as directory:
        svc=MemoryService(Path(directory)/'smoke.db',adapter_factory=factory,erasure_backend_id='local:budget-rc2')
        def ingest(k,owner,value,session):
            m=HumanMessage(k,'desk',owner,'记住：'+value,time.time(),session)
            svc.ingest(m);svc.drain();return m.key
        def sources(result):
            assert result.count
            with svc.store.engine() as engine:
                items=json.loads(engine.db.execute('SELECT items FROM my_receipts WHERE id=?',(result.receipt,)).fetchone()[0])
                out=set()
                for it in items:
                    doc=engine.row(it['id']);assert it['revision']==doc['revision']
                    out.update(json.loads(doc['source_ids']))
                return out
        a=ingest('a','A','周五把蓝色笔记本寄给青禾书店，因为编辑需要核对草稿。','journal-a')
        b=ingest('b','B','周五把绿色行李箱寄到机场。','journal-b')
        first=svc.context('desk','A','上次为什么把笔记本寄给书店？',proactive=False)
        assert a in sources(first) and b not in sources(first)
        trace=factory.last_backend.index.last_trace.copy()
        assert trace['selected'].startswith('zh_budget_') and trace['reranker_pairs']>=1
        snapshot=next(reversed(factory._snapshots.values())).documents
        assert any(d['metadata'].get('session')=='journal-a' for d in snapshot)
        assert all(d['metadata'].get('session')!='journal-b' for d in snapshot)
        date=ingest('c','A','2025年6月8日在书店把地图交给编辑。','journal-a')
        assert date in sources(svc.context('desk','A','（提问时间：2025-06-30）6月8日我把什么交给了编辑？',proactive=False))
        left=ingest('d','A','青禾项目的负责人是林岚。','journal-a')
        right=ingest('e','A','林岚在杭州工作。','journal-a')
        assert sources(svc.context('desk','A','青禾项目的负责人在哪座城市工作？',proactive=False))=={left,right}
        svc.forget('desk','A');assert not svc.context('desk','A','之前在哪里工作？',proactive=False).count
        assert b in sources(svc.context('desk','B','上次寄了什么行李？',proactive=False))
    # Additional actual public, anonymized group transcripts stay local.
    import importlib.util
    normalizer=HOME/'moyuan-2.4.3/tools/benchmark_memory.py'
    assert sha(normalizer)==read(PREV/'logs/group-plan.json')['normalizer']
    old_paths=sys.path[:]
    try:
        spec=importlib.util.spec_from_file_location('rc2_public_group_normalizer',normalizer)
        norm=importlib.util.module_from_spec(spec);spec.loader.exec_module(norm)
    finally:sys.path[:]=old_paths
    qmap={q['id']:q for q in read(HOME/'runs/sealed/test.queries.json')}
    contexts=read(HOME/'data/groupassist/dataset/contexts.json')
    group_factory=from_config(cfg,memory_profile='group_chat')
    group_factory.embedding,group_factory.reranker=factory.embedding,factory.reranker
    seen=set()
    for prior in read(PREV/'logs/profiles-verified.json')['rankings']:
        q=qmap[prior['id']];g=q['group']
        if g in seen:continue
        permitted=[d for d in norm.citation_documents(g,contexts[g]) if d['metadata']['turn']<q['cutoff']]
        backend=group_factory._backends(permitted)['hybrid']
        try:assert [d['id'] for d in backend.search(q['query'],limit=10)]==prior['ids']
        finally:backend.close()
        seen.add(g)
        if len(seen)==4:break
    assert len(seen)==4
    save(LOG/'service.json',{'installed':True,'host':'2.4.7','scope_and_erasure':True,'session_verified':True,
        'dated_and_KAG_receipts':True,'live_selected':trace['selected'],'all_budget_branches':True,'group_regression_unchanged':len(seen)})
    print('service verified',trace['selected'],len(seen),flush=True)
if __name__=='__main__':main()
