"""Exercise the installed profile entry, 24 fresh real chat queries and the timeline MemoryService."""
import importlib.util
import json
import sys
import tempfile
import time
from pathlib import Path
from bench_zh import HOME, LOG, POLICY, ROOT, TMP, read, sha, write
def main():
    plan=read(LOG/'profile-plan.json');assert sha(Path(__file__))==plan['source']
    target=(TMP/'profiles-installed').resolve()
    for n in list(sys.modules):
        if n=='moyuan' or n.startswith(('moyuan.','moyuan_')):sys.modules.pop(n)
    sys.path.insert(0,str(target))
    import moyuan
    import moyuan_chinese
    import moyuan_kag_learned
    import moyuan_chinese_memory
    for module in (moyuan,moyuan_chinese,moyuan_kag_learned,moyuan_chinese_memory):
        assert target in Path(module.__file__).resolve().parents
    from moyuan import HumanMessage,MemoryService
    from moyuan_chinese_memory import ChineseMemoryFactory
    from moyuan_kag_learned import KagLearnedFactory
    cfg={'embedding_path':str(HOME/'models/Qwen3-Embedding-0.6B'),'reranker_path':str(HOME/'models/Qwen3-Reranker-0.6B'),
         'device':'cuda','policy_path':str(POLICY),'batch_size':32,'cache_entries':0}
    small={k:v for k,v in cfg.items() if k!='policy_path'}
    assert type(ChineseMemoryFactory.from_config(small)) is KagLearnedFactory
    assert type(ChineseMemoryFactory.from_config(small,memory_profile='group_chat')) is KagLearnedFactory
    try:ChineseMemoryFactory.from_config(small,memory_profile='typo')
    except ValueError:pass
    else:raise AssertionError('invalid profile accepted')
    candidate=ChineseMemoryFactory.from_config(cfg,memory_profile='group_chat')
    reference=KagLearnedFactory(candidate.embedding,candidate.reranker,configuration=candidate.configuration,cache_entries=0)
    paths=sys.path[:]
    try:
        normalizer=HOME/'moyuan-2.4.3/tools/benchmark_memory.py'
        spec=importlib.util.spec_from_file_location('turns_for_verification',normalizer)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    finally:sys.path[:]=paths
    queries={q['id']:q for q in read(HOME/'runs/sealed/test.queries.json')}
    contexts=read(HOME/'data/groupassist/dataset/contexts.json')
    old={r['id'] for r in read(LOG/'group-rankings.json')};rows=[]
    for group,ids in sorted(plan['sample'].items()):
        docs=module.citation_documents(group,contexts[group])
        for qid in ids:
            assert qid not in old
            q=queries[qid];eligible=[d for d in docs if d['metadata']['turn']<q['cutoff']]
            valid={d['id'] for d in eligible}
            results=[]
            for factory in (reference,candidate):
                backend=factory._backends(eligible)['hybrid']
                items=backend.search(q['query'],limit=10)
                found=[d['id'] for d in items];assert set(found)<=valid
                results.append(found);backend.close()
            assert results[0]==results[1]
            rows.append({'id':qid,'ids':results[1]})
        print('preserved',len(rows),flush=True)
    candidate.close();reference.close();del candidate,reference
    factory=ChineseMemoryFactory.from_config(cfg,memory_profile='personal_timeline')
    assert type(factory) is moyuan_chinese.ChineseMemoryFactory and factory.chinese_preset==read(LOG/'selected.json')['preset']
    with tempfile.TemporaryDirectory(dir=TMP) as temp:
        service=MemoryService(Path(temp)/'profile.db',adapter_factory=factory,erasure_backend_id='local:profile-smoke')
        for key,author,msg in [('a','A','记住：2025年5月8日在青禾书店买了蓝色笔记本'),('b','B','记住：2025年5月8日在远山超市买了绿色本子')]:
            service.ingest(HumanMessage(key,'scope',author,msg,time.time()));service.drain()
        q='（提问时间：2025-06-01）5月8日我在青禾书店买了什么？'
        ctx=service.context('scope','A',q,proactive=False);assert ctx.count
        trace=factory.last_backend.index.last_trace['selected'];assert trace=='zh_hybrid'
        with service.store.engine() as e:
            receipt=json.loads(e.db.execute('SELECT items FROM my_receipts WHERE id=?',(ctx.receipt,)).fetchone()[0])
            for i in receipt:
                row=e.row(i['id']);assert i['revision']==row['revision'] and '绿色本子' not in row['text']
        service.forget('scope','A');assert not service.context('scope','A',q,proactive=False).count
    factory.close()
    write(LOG/'profiles-verified.json',{'group_fresh_equal':len(rows),'group_count':len(plan['sample']),'prior_excluded':len(old),
          'general_and_group_use_original':True,'timeline_service':trace,'owner_receipts_and_forget':True,
          'installed_modules_only':True,'rankings':rows,'kit_sha256':plan['zip']})
if __name__=='__main__':main()

