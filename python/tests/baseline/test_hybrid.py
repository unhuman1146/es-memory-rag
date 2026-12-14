"""Real jieba/FTS5/MemoryEngine; deterministic model doubles, no cloud calls."""
import json
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from memory_engine import MemoryEngine, load_config
from test_chat_path import event, fact, NOW
from adapters.keyword_store import HybridSqliteStore, JiebaTokenizer, KeywordIndexNotReady
from adapters.vector_store import SqliteVectorStore
from adapters.rag_adapter import RAGAdapter
from adapters.hybrid import HybridRAGAdapter
from adapters.chat_path import ChatPath
from adapters.context_pager import ContextPager, PagerConfig
from adapters.sync import sync_once
from adapters.rerank import LexicalReranker


class Embedding:
    dim = 2
    def cache_identity(self):
        return {'provider':'test','model':'controlled','version':'1','dim':2}
    def embed(self,texts):
        # Semantic-only memory shares query vector; keyword-only one is orthogonal.
        return [[0.0,1.0] if '"facts"' in t and '杭州' not in t else [1.0,0.0] for t in texts]


class Reranker:
    backend = 'test-double'
    def __init__(self):self.seen=[]
    def rerank(self,query,documents):
        self.seen.append(documents)
        return [{'index':i,'score':0.95 if '墨渊' in t else 0.8} for i,t in enumerate(documents)]


@unittest.skipUnless(importlib.util.find_spec('jieba'), 'optional hybrid dependency: install requirements-hybrid.txt')
class HybridTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.tokenizer=JiebaTokenizer(extra_words=['墨渊'])
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        self.engine=MemoryEngine(self.root/'memory.db',load_config())
        self.store=HybridSqliteStore(self.root/'index.db',self.tokenizer)
        self.emb=Embedding();self.reranker=Reranker()
        self.adapter=HybridRAGAdapter(self.emb,self.store,engine=self.engine,reranker=self.reranker,
                                      min_relevance=0.51,rerank_min_relevance=0.5)
    def tearDown(self):
        self.store.close();self.engine.close();self.tmp.cleanup()
    def put(self,mid,obj='墨渊支持中文记忆',visibility='shared',weight=50):
        eid='event-'+mid
        self.engine.process_event(event(eid=eid,mid=mid,content=eid,weight=weight,
            visibility=visibility,facts=[fact(obj=obj,eid=eid)]),NOW)
        sync_once(self.engine,self.adapter)
    def ask(self,requester='qq:10001'):
        return ChatPath(self.engine,self.adapter,min_relevance=0.51,clock=lambda:NOW).inject(
            [{'role':'user','content':'墨渊'}],requester=requester,user_initiated=True)

    def test_keyword_recovers_below_cosine_floor_and_reaches_reranker(self):
        self.put('keyword')
        old=RAGAdapter(self.emb,self.store,engine=self.engine,min_relevance=0.51)
        self.assertEqual(old.search('墨渊',{'requester':'qq:10001'}),[])
        report=self.ask()
        self.assertEqual(report['stats']['injected'],1,report)
        self.assertIn('墨渊',self.reranker.seen[0][0])

    def test_independent_branches_and_rrf_dedupe(self):
        self.put('keyword');self.put('semantic','杭州工作');self.put('both','杭州墨渊项目')
        hits=self.adapter.search('墨渊',{'requester':'qq:10001'})
        sources={x['memory_id']:x['retrieval_sources'] for x in hits}
        self.assertEqual(sources['keyword'],['keyword'])
        self.assertEqual(sources['semantic'],['vector'])
        self.assertEqual(sources['both'],['vector','keyword'])
        self.assertEqual(len(hits),3)
        self.assertEqual(hits[0]['memory_id'],'both')

    def test_private_not_sent_to_reranker(self):
        self.put('private',visibility='private')
        self.assertEqual(self.ask(requester='intruder')['stats']['injected'],0)
        self.assertEqual(self.reranker.seen,[])

    def test_authority_rejects_stale_and_deleted_keyword_rows(self):
        self.put('stale');self.put('deleted');self.put('archived');self.put('purged')
        self.engine.db.execute("UPDATE memories SET revision=revision+1 WHERE id='stale'")
        self.engine.db.execute("UPDATE memories SET deleted_at=? WHERE id='deleted'",(NOW,))
        self.engine.db.execute("UPDATE memories SET profile='archived' WHERE id='archived'")
        self.engine.db.execute("UPDATE memories SET purged=1 WHERE id='purged'")
        self.engine.db.commit()
        self.assertEqual(self.adapter.search('墨渊',{'requester':'qq:10001'}),[])

    def test_recheck_after_rerank_race(self):
        self.put('private')
        original=self.reranker.rerank
        def change(query,docs):
            self.engine.db.execute("UPDATE memories SET visibility='private',owner='other' WHERE id='private'")
            self.engine.db.commit()
            return original(query,docs)
        self.reranker.rerank=change
        report=self.ask()
        self.assertEqual(report['stats']['injected'],0,report)

    def test_low_rerank_and_unscored_high_weight_are_not_injected(self):
        self.put('one',weight=89);self.put('two',weight=89)
        self.reranker.rerank=lambda q,d:[{'index':0,'score':0.1}]
        report=self.ask()
        self.assertEqual(report['stats']['injected'],0,report)
        self.assertEqual(len(report['omitted']),2)

    def test_missing_failed_or_lexical_reranker_fail_closed(self):
        self.put('one')
        for reranker in (None,LexicalReranker()):
            self.adapter.reranker=reranker
            self.assertEqual(self.ask()['stats']['injected'],0)
        self.adapter.reranker=self.reranker
        self.reranker.rerank=lambda q,d:(_ for _ in ()).throw(RuntimeError('offline'))
        self.assertEqual(self.ask()['stats']['injected'],0)

    def test_no_keyword_disguised_as_vector_on_embedding_failure(self):
        self.put('one')
        self.emb.embed=lambda texts:(_ for _ in ()).throw(RuntimeError('embedding unavailable'))
        report=self.ask()
        self.assertIn('embedding unavailable',report['error'])
        self.assertEqual(report['stats']['injected'],0)

    def test_retrieval_does_not_reinforce_or_write_authority(self):
        self.put('one')
        before=dict(self.engine.row('one'))
        self.ask();self.ask()
        self.assertEqual(before,dict(self.engine.row('one')))

    def test_base_writer_updates_and_deletes_both_indexes(self):
        self.put('one');self.store.keyword_search('墨渊')
        base=SqliteVectorStore(self.store.path)
        try:
            rows=base.chunks_of('one')
            base.upsert('one',2,['海豚研究'],[[0,1]],rows[0]['metadata'],'new-hash')
            self.assertEqual(self.store.keyword_search('墨渊'),[])
            self.assertEqual(self.store.keyword_search('海豚')[0]['revision'],2)
            base.delete('one')
            self.assertEqual(self.store.db.execute('SELECT COUNT(*) FROM keyword_chunks').fetchone()[0],0)
            self.assertEqual(self.store.keyword_search('海豚'),[])
        finally:base.close()

    def test_failed_segmentation_keeps_pending_and_retries(self):
        self.put('one')
        with patch.object(self.tokenizer,'tokens',side_effect=RuntimeError('segment failed')):
            with self.assertRaises(RuntimeError):self.store.sync_keywords()
        self.assertEqual(self.store.pending_keywords(),1)
        self.assertEqual(len(self.store.keyword_search('墨渊')),1)

    def test_concurrent_writer_cannot_commit_obsolete_tokens(self):
        self.put('one');base=SqliteVectorStore(self.store.path)
        original=self.tokenizer.tokens
        fired=[]
        def mutate(text):
            if not fired:
                fired.append(True);rows=base.chunks_of('one')
                base.upsert('one',2,['新海豚'],[[0,1]],rows[0]['metadata'],'updated')
            return original(text)
        try:
            with patch.object(self.tokenizer,'tokens',side_effect=mutate):
                self.assertEqual(self.store.sync_keywords()['processed'],0)
            self.assertEqual(self.store.keyword_search('墨渊'),[])
            self.assertEqual(len(self.store.keyword_search('海豚')),1)
        finally:base.close()

    def test_existing_vector_database_backfills_without_embedding(self):
        path=self.root/'old.db';old=SqliteVectorStore(path)
        old.upsert('old',1,['墨渊资料'],[[1,0]],{},'hash');old.close()
        new=HybridSqliteStore(path,self.tokenizer)
        try:
            self.assertEqual(new.pending_keywords(),1)
            self.assertEqual(new.keyword_search('墨渊')[0]['memory_id'],'old')
        finally:new.close()

    def test_restart_preserves_index_and_avoids_retokenizing_unchanged_docs(self):
        self.put('one');self.store.keyword_search('墨渊');self.store.close()
        self.store=HybridSqliteStore(self.root/'index.db',self.tokenizer)
        self.assertEqual(self.store.pending_keywords(),0)
        with patch.object(self.tokenizer,'tokens',wraps=self.tokenizer.tokens) as tokens:
            self.store.keyword_search('墨渊')
            self.assertEqual(tokens.call_count,1)  # query only

    def test_match_syntax_is_data_and_punctuation_is_empty(self):
        self.put('one')
        self.assertEqual(self.store.keyword_search('!!! " "'),[])
        self.store.keyword_search('墨渊" OR * NOT (x)')
        self.assertEqual(self.store.count('one'),1)

    def test_config_and_legacy_behavior(self):
        with self.assertRaises(ValueError):ChatPath(self.engine,self.adapter,require_rerank=False)
        with self.assertRaises(ValueError):HybridRAGAdapter(self.emb,self.store,rerank_min_relevance=float('nan'))
        plain=SqliteVectorStore(self.root/'plain.db')
        try:
            self.assertIsNone(plain.db.execute("SELECT name FROM sqlite_master WHERE name='keyword_chunks'").fetchone())
        finally:plain.close()

    def test_tokenizer_drift_is_explicit(self):
        with patch.object(self.tokenizer,'identity','different'):
            with self.assertRaises(KeywordIndexNotReady):HybridSqliteStore(self.store.path,self.tokenizer)

    def test_bound_query_and_empty_input(self):
        self.assertEqual(self.adapter.search(''),[])
        with self.assertRaises(ValueError):self.adapter.search('墨渊',limit=-1)
        self.assertEqual(self.store.keyword_search('unused '*10000),[])

    def test_distinct_matching_chunks_survive_memory_deduplication(self):
        self.put('both')
        old=self.store.chunks_of('both')[0]
        self.store.upsert('both',old['revision'],['杭州出差','墨渊编号'],[[1,0],[0,1]],old['metadata'],old['projection_hash'])
        hits=self.adapter.search('墨渊',{'requester':'qq:10001'})
        self.assertEqual(len(hits),1)
        self.assertIn('杭州',hits[0]['text']);self.assertIn('墨渊',hits[0]['text'])

    def test_refill_after_many_stale_keyword_hits(self):
        for i in range(12):self.put('a%02d'%i)
        self.put('z-valid')
        self.engine.db.execute("UPDATE memories SET deleted_at=? WHERE id LIKE 'a%'",(NOW,))
        self.engine.db.commit()
        hits=self.adapter.search('墨渊',{'requester':'qq:10001'},limit=1)
        self.assertEqual([h['memory_id'] for h in hits],['z-valid'])

    def test_atomic_vector_write_failure_preserves_keywords(self):
        self.put('one');self.store.keyword_search('墨渊')
        with self.assertRaises(ValueError):
            self.store.upsert('one',2,['坏数据'],[[float('nan'),0]],{},'bad')
        self.assertEqual(len(self.store.keyword_search('墨渊')),1)

    def test_incomplete_backfill_is_explicit(self):
        for i in range(130):
            self.store.upsert('row%d'%i,1,['墨渊'],[[0,1]],{},'hash')
        with self.assertRaises(KeywordIndexNotReady):self.store.keyword_search('墨渊')
        while self.store.pending_keywords():self.store.sync_keywords()
        self.assertEqual(len(self.store.keyword_search('墨渊',limit=0)),130)

    def test_hybrid_still_obeys_injection_gate_and_budget(self):
        self.put('gated');self.put('allowed');self.put('extra')
        original=self.engine.injection_allowed
        def gate(mid,now,user_initiated):
            return mid!='gated' and original(mid,now,user_initiated)
        with patch.object(self.engine,'injection_allowed',side_effect=gate):
            path=ChatPath(self.engine,self.adapter,min_relevance=0.51,top_k=1,token_budget=200,clock=lambda:NOW)
            report=path.inject([{'role':'user','content':'墨渊'}],requester='qq:10001',user_initiated=True)
        self.assertEqual(report['stats']['injected'],1,report)
        self.assertLessEqual(report['tokens'],200)
        self.assertNotIn('gated',[item['memory_id'] for item in report['injected']])

    def test_default_policy_is_fifteen_memories_and_six_thousand_tokens(self):
        for engine in (self.engine, None):
            path=ChatPath(engine,self.adapter)
            self.assertEqual((path.top_k,path.token_budget),(15,6000))
        self.assertEqual(PagerConfig().normal_memory_tokens,6000)
        example=json.loads((Path(__file__).resolve().parent.parent/'assets'/'working-set.example.json').read_text())
        self.assertEqual(example['normal_memory_tokens'],6000)

    def test_fifteen_is_final_cap_not_reranker_input_cap(self):
        for i in range(20):self.put('rank-%02d'%i)
        seen=[]
        def rerank(query,documents):
            seen.extend(documents)
            # Return in reverse order; final selection must follow scores.
            return [{'index':i,'score':0.99-i*0.01} for i in reversed(range(len(documents)))]
        self.reranker.rerank=rerank
        report=self.ask()
        self.assertEqual(len(seen),20)
        self.assertEqual([c['memory_id'] for c in report['injected']],['rank-%02d'%i for i in range(15)])
        self.assertEqual(sum(x['reason']=='top_k' for x in report['omitted']),5)
        self.assertLessEqual(report['tokens'],6000)

    def test_fewer_than_fifteen_passing_scores_are_never_padded(self):
        for i in range(20):self.put('floor-%02d'%i,weight=50 if i<8 else 89)
        def rerank(query,documents):
            scores=[]
            for i,doc in enumerate(documents):
                # Seven clear passes and one exact pass; low-score and
                # unscored memories have larger weights and still stay out.
                n=int(doc.split('event-floor-')[1][:2])
                if n==19:continue
                scores.append({'index':i,'score':0.9 if n<7 else 0.5 if n==7 else 0.49})
            return scores
        self.reranker.rerank=rerank
        report=self.ask()
        self.assertEqual({c['memory_id'] for c in report['injected']},{'floor-%02d'%i for i in range(8)})
        self.assertEqual(sum(x['reason']=='below_rerank_relevance_or_unscored' for x in report['omitted']),12)

    def test_six_thousand_budget_trims_long_memories_and_survives_paging(self):
        for i in range(15):self.put('long-%02d'%i,'墨渊'+('长篇资料'*225))
        path=ChatPath(self.engine,self.adapter,clock=lambda:NOW)
        direct=self.ask()
        pager=ContextPager(acl=lambda row,requester:True)
        frame=pager.prepare(system='system',ledger='',current='墨渊',history=[],
                            requester='qq:10001',scope='test',path=path,user_initiated=True)
        for report in (direct,frame.memory_report):
            self.assertGreater(report['tokens'],1200)
            self.assertLessEqual(report['tokens'],6000)
            self.assertEqual(report['budget']['limit'],6000)
            self.assertGreater(report['stats']['injected'],0)
            self.assertLess(report['stats']['injected'],15)
            self.assertGreater(report['stats']['dropped_by_budget'],0)
            self.assertTrue(all(c['rerank_score']>=self.adapter.rerank_min_relevance for c in report['injected']))

    def test_unscored_association_cannot_bypass_hybrid_score_floor(self):
        with self.assertRaisesRegex(ValueError,'unscored association'):
            ChatPath(self.engine,self.adapter,assoc=True)


if __name__=='__main__':
    if not importlib.util.find_spec('jieba'):
        raise SystemExit('Install requirements-hybrid.txt before running hybrid verification')
    unittest.main(verbosity=2)
