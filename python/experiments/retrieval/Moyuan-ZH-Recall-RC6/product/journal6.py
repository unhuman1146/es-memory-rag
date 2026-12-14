"""Exercise the frozen policy with a verbatim journal in the actual 2.4.7 service."""
import types,tempfile,time
from env6 import *
from moyuan import MemoryService,HumanMessage
import moyuan_record_memory as mod
def main():
    cfg={'embedding_path':str(HOME/'models/Qwen3-Embedding-0.6B'),'reranker_path':str(HOME/'models/Qwen3-Reranker-0.6B'),
         'policy_path':str(POLICY),'cache_entries':1,'batch_size':32,'device':'cuda'}
    pm=types.ModuleType('moyuan_record_policy');pm.POLICY=read(LOG/'fitted.json')['policy'];sys.modules[pm.__name__]=pm
    factory=mod.from_config(cfg,memory_profile='personal_timeline')
    class Curator:
        def extract(self,m):return [dict(predicate='原话',object=m.text,evidence=m.text,negated=False)]
    with tempfile.TemporaryDirectory(dir=TMP) as w:
        svc=MemoryService(Path(w)/'journal.db',curator=Curator(),adapter_factory=factory,erasure_backend_id='local:rc6-journal')
        for i,v in enumerate(('蓝色笔记本交给编辑核对草稿。','周五去书店寄出样书。','红色水杯放在书架上。')):
            svc.ingest(HumanMessage(str(i),'lab','owner',f'2025-07-0{i+1}\n记录人：'+v,time.time(),'journal'))
        svc.drain();res=svc.context('lab','owner','那本蓝色笔记本交给了谁？',proactive=False)
        tr=factory.last_backend.index.last_trace
        assert res.count and tr['kind']=='dated_records' and tr['shared'],(res.count,tr)
    save(LOG/'journal.json',{'trace':tr,'source_projection_verified':True,'runtime':sha(ROOT/'product/moyuan_record_memory.py')});print(tr)
if __name__=='__main__':main()
