"""Check the installed artifact, source isolation, erasure, token boundaries and KAG."""
import json
from pathlib import Path
import sys
import tempfile
import time
from env7 import TMP,LOG,HOME,POLICY,read,save

def main():
    for k in list(sys.modules):
        if k=='moyuan' or k.startswith(('moyuan.','moyuan_')):sys.modules.pop(k)
    site=TMP/'final-installed';sys.path.insert(0,str(site))
    import moyuan
    from moyuan import HumanMessage,MemoryService
    import moyuan_order_memory as mod
    import moyuan_budget_router as pool
    from moyuan_order_policy import POLICY as p
    from moyuan_kag_learned import KagLearnedFactory
    assert all(site in Path(m.__file__).resolve().parents for m in (mod,pool,moyuan))
    assert p==read(LOG/'selected.json')['policy']
    assert mod.previous.previous.attributed('甲：一起讨论。\n乙：我订的是周五的票。','乙订了哪天的票')=='乙：我订的是周五的票。'
    cfg={'embedding_path':str(HOME/'models/Qwen3-Embedding-0.6B'),'reranker_path':str(HOME/'models/Qwen3-Reranker-0.6B'),
         'policy_path':str(POLICY),'cache_entries':1,'batch_size':32,'device':'cuda'}
    assert type(mod.from_config(cfg)) is KagLearnedFactory and type(mod.from_config(cfg,memory_profile='group_chat')) is KagLearnedFactory
    try:mod.from_config({},memory_profile='personal_timeline')
    except ValueError:pass
    else:raise AssertionError('missing policy accepted')
    factory=mod.from_config(cfg,memory_profile='personal_timeline')
    with tempfile.TemporaryDirectory(dir=TMP) as wd:
        svc=MemoryService(Path(wd)/'host.db',adapter_factory=factory,erasure_backend_id='local:record-rc7')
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
        assert trace['selected']=='zh_evidence_order' and trace['physical_tokens']>0
        date=add('c','A','2025年6月8日在书店把地图交给编辑。','A1')
        assert date in sources(svc.context('desk','A','（提问时间：2025-06-30）6月8日我把什么交给了编辑？',proactive=False))
        lead=add('d','A','青禾项目的负责人是林岚。','A1');city=add('e','A','林岚在杭州工作。','A1')
        assert sources(svc.context('desk','A','青禾项目的负责人在哪座城市工作？',proactive=False))=={lead,city}
        svc.forget('desk','A');assert not svc.context('desk','A','之前在哪里工作？',proactive=False).count
        assert b in sources(svc.context('desk','B','上次寄了什么行李？',proactive=False))
    # The public curator hook can ingest a journal entry as a verbatim, source-linked memory.
    class JournalCurator:
        def extract(self,message):
            return [dict(predicate='原话',object=message.text,evidence=message.text,negated=False)]
    with tempfile.TemporaryDirectory(dir=TMP) as wd:
        journal=MemoryService(Path(wd)/'journal.db',curator=JournalCurator(),adapter_factory=factory,erasure_backend_id='local:journal-rc7')
        for i,body in enumerate(('书店的蓝色笔记本交给编辑核稿。','公交卡放在书房抽屉。','周五送样书到书店。')):
            journal.ingest(HumanMessage(str(i),'desk','journal',f'2025-07-0{i+1}\n编辑：'+body,time.time(),'entries'))
        journal.drain()
        out=journal.context('desk','journal','那本蓝色笔记本交给了谁？',proactive=False)
        assert out.count
        structured=factory.last_backend.index.last_trace.copy()
        assert structured['kind']=='dated_records' and structured['shared'] and structured['physical_tokens']<=p['records']['budget']
    with tempfile.TemporaryDirectory(dir=TMP) as wd:
        dialogue_db=MemoryService(Path(wd)/'dialogue.db',curator=JournalCurator(),adapter_factory=factory,erasure_backend_id='local:transcript-rc7')
        for j,txt in enumerate(('小林：我想看蓝色封面的诗集。\n阿青：我下午去书店带给你。','阿青：我的车票已经寄出了。\n小林：明天收件。','小林：我更喜欢热茶。\n阿青：我记下来了。')):
            dialogue_db.ingest(HumanMessage(str(j),'desk','dialogue',txt,time.time(),'dialogue'))
        dialogue_db.drain()
        reply=dialogue_db.context('desk','dialogue','小林想看什么书？',proactive=False)
        assert reply.count and factory.last_backend.index.last_trace['kind']=='dialogue_order'
        discourse=dict(factory.last_backend.index.last_trace)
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
    save(LOG/'service.json',{'offline_installed':True,'actual_route':trace,'journal_route':structured,'transcript_route':discourse,'scope_erasure':True,'date_and_kag':True,'english_equal':4,'speaker_attribution':True})
    print('host verified',trace['physical_tokens'],flush=True)
if __name__=='__main__':main()
