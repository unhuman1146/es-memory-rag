"""Check the installed artifact, source isolation, erasure, token boundaries and KAG."""
import json
from pathlib import Path
import sys
import tempfile
import time
from holdout import TMP,LOG,HOME,POLICY,read,save

def main():
    for k in list(sys.modules):
        if k=='moyuan' or k.startswith(('moyuan.','moyuan_')):sys.modules.pop(k)
    site=TMP/'installed';sys.path.insert(0,str(site))
    import moyuan
    from moyuan import HumanMessage,MemoryService
    import moyuan_token_memory as mod
    import moyuan_budget_router as pool
    from moyuan_token_policy import POLICY as p
    from moyuan_kag_learned import KagLearnedFactory
    assert all(site in Path(m.__file__).resolve().parents for m in (mod,pool,moyuan))
    assert p==read(LOG/'frozen.json')['policy']
    assert mod.focused([9]*300+[2,3,4]+[9]*40,32,{2:2,3:2,4:2},{(2,3),(3,4)},[10]).count(3)==1
    for batch in [1,3,7,32]:
        for sizes in [[0],[10]*3,[1]*8+[2000]*8,[10,35,75,120,20,1024]]:
            for overhead in (75,280):
                n,cap,total=mod.allocate(sizes,overhead,512,batch,p,.6)
                ll=[overhead+min(cap,s) for s in sizes[:n]];chunks=mod.blocks(ll,batch)
                assert sum(len(b)*max(ll[j] for j in b) for b in chunks)<=total
                assert sorted(j for b in chunks for j in b)==list(range(n))
    cfg={'embedding_path':str(HOME/'models/Qwen3-Embedding-0.6B'),'reranker_path':str(HOME/'models/Qwen3-Reranker-0.6B'),
         'policy_path':str(POLICY),'cache_entries':1,'batch_size':32,'device':'cuda'}
    assert type(mod.from_config(cfg)) is KagLearnedFactory and type(mod.from_config(cfg,memory_profile='group_chat')) is KagLearnedFactory
    try:mod.from_config({},memory_profile='personal_timeline')
    except ValueError:pass
    else:raise AssertionError('missing policy accepted')
    factory=mod.from_config(cfg,memory_profile='personal_timeline')
    with tempfile.TemporaryDirectory(dir=TMP) as wd:
        svc=MemoryService(Path(wd)/'host.db',adapter_factory=factory,erasure_backend_id='local:token-rc3')
        def add(k,owner,text,session):
            m=HumanMessage(k,'desk',owner,'记住：'+text,time.time(),session);svc.ingest(m);svc.drain();return m.key
        def sources(reply):
            assert reply.count
            with svc.store.engine() as eng:
                entries=json.loads(eng.db.execute('SELECT items FROM my_receipts WHERE id=?',(reply.receipt,)).fetchone()[0])
                ids=set()
                for t in entries:
                    rec=eng.row(t['id']);assert t['revision']==rec['revision'];ids.update(json.loads(rec['source_ids']))
                return ids
        a=add('a','A','周五把蓝色笔记本寄给青禾书店，因为编辑需要核对草稿。','A1')
        b=add('b','B','周五把绿色行李箱寄到机场。','B1')
        hits=sources(svc.context('desk','A','上次为什么把笔记本寄给书店？',proactive=False))
        assert a in hits and b not in hits
        trace=factory.last_backend.index.last_trace.copy()
        assert trace['selected']=='zh_token_budget' and 0<trace['padded_tokens']<=trace['budget']
        date=add('c','A','2025年6月8日在书店把地图交给编辑。','A1')
        assert date in sources(svc.context('desk','A','（提问时间：2025-06-30）6月8日我把什么交给了编辑？',proactive=False))
        lead=add('d','A','青禾项目的负责人是林岚。','A1');city=add('e','A','林岚在杭州工作。','A1')
        assert sources(svc.context('desk','A','青禾项目的负责人在哪座城市工作？',proactive=False))=={lead,city}
        svc.forget('desk','A');assert not svc.context('desk','A','之前在哪里工作？',proactive=False).count
        assert b in sources(svc.context('desk','B','上次寄了什么行李？',proactive=False))
    # Compare installed English dispatch with the previous factory over identical visible documents.
    import moyuan_budget_memory
    prior=moyuan_budget_memory.from_config(cfg,memory_profile='personal_timeline')
    docs=[{'id':str(i),'text':v,'metadata':{'turn':i,'speaker':'self','chronological':True}} for i,v in enumerate(
        ['Nora moved to York.','Nora prefers green tea.','The map is in the blue folder.','The group meets on Friday.'])]
    for q in ('Where did Nora move?','Which tea does Nora prefer?','Where is the map?','When does the group meet?'):
        ranks=[]
        for fac in (factory,prior):
            be=fac._backends(docs)['hybrid']
            try:ranks.append([d['id'] for d in be.search(q,limit=4)])
            finally:be.close()
        assert ranks[0]==ranks[1]
    save(LOG/'service.json',{'offline_installed':True,'actual_route':trace,'scope_erasure':True,'date_and_kag':True,'english_equal':4,'batch_shape_tests':True})
    print('host verified',trace['padded_tokens'],flush=True)
if __name__=='__main__':main()
