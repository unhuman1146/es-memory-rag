"""Exercise the packaged host entry, model route, provenance, isolation and forgetting."""
from experiment_common import ROOT,HOME,LOG,TMP,POLICY,environment,write
environment()
import json
import tempfile
import time
from pathlib import Path
from moyuan import HumanMessage,MemoryService
from moyuan_kag_learned import KagLearnedFactory
def main():
    factory=KagLearnedFactory.from_config({'embedding_path':str(HOME/'models/Qwen3-Embedding-0.6B'),
        'reranker_path':str(HOME/'models/Qwen3-Reranker-0.6B'),'device':'cuda','cache_entries':2,'batch_size':32,'policy_path':str(POLICY)})
    with tempfile.TemporaryDirectory(dir=TMP) as f:
        service=MemoryService(Path(f)/'demo.db',adapter_factory=factory,erasure_backend_id='local:kag-experiment')
        def remember(i,author,text):
            msg=HumanMessage(i,'scope',author,text,time.time());service.ingest(msg);service.drain();return msg.key
        lead=remember('a','A','记住：青禾项目的负责人是林岚')
        remember('b','B','记住：林岚在北京工作')
        q='青禾项目的负责人在哪座城市工作？'
        assert not service.context('scope','A',q,proactive=False).count
        city=remember('c','A','记住：林岚在杭州工作')
        en_lead=remember('e','A','The lead of Project Cedar is Alice.')
        en_city=remember('f','A','Alice works in York.')
        for query,expected in [(q,{lead,city}),('Where does the lead of Project Cedar work?',{en_lead,en_city})]:
            context=service.context('scope','A',query,proactive=False)
            assert context.count==2
            with service.store.engine() as e:
                receipt=json.loads(e.db.execute('SELECT items FROM my_receipts WHERE id=?',(context.receipt,)).fetchone()[0])
                found=set()
                for item in receipt:
                    row=e.row(item['id']);assert item['revision']==row['revision']
                    found.update(json.loads(row['source_ids']))
                assert found==expected
        factory.enable_english_cap()
        normal=service.context('scope','A','What do we know about Alice?',proactive=False)
        assert normal.count and factory.cache_misses and factory.embedding._model is not None
        # Verify a real reranker forward pass even if the tiny fixture picked a cheap route.
        probs=factory.reranker.score('Where does Alice work?',['Alice works in York.','The shop sells ink.'])
        assert probs[0]>probs[1]
        remember('n','A','记住：林岚不在杭州工作')
        assert not service.context('scope','A',q,proactive=False).count
        service.forget('scope','A')
        assert not service.context('scope','A',q,proactive=False).count
        assert service.context('scope','B','北京工作',proactive=False).count
        factory.close()
        write(LOG/'service.json',{'version':'2.4.7','two_proofs_and_receipts':True,'scope_negative_forget':True,
            'learned_fallback':True,'model_probe_scores':probs})
if __name__=='__main__':main()

