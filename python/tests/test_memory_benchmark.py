import importlib.util
from pathlib import Path
import unittest

SPEC=importlib.util.spec_from_file_location('memory_eval',Path(__file__).resolve().parents[1]/'tools/benchmark_memory.py')
benchmark=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(benchmark)


class BenchmarkTests(unittest.TestCase):
    def test_repeated_turn_ids_preserve_all_distinct_text_without_extra_citations(self):
        docs=benchmark.citation_documents('group',[[2,'a','old'],[2,'b','also old'],
                                                 [3,'c','future'],[2,'a','old'],[1,'a','']])
        self.assertEqual([x['id'] for x in docs],['group:2','group:3'])
        self.assertEqual(docs[0]['text'],'a: old\nb: also old')
        self.assertNotIn('future',docs[0]['text'])
        self.assertEqual(benchmark.measures([docs[0]['id']],['group:2'])['recall10'],1)

    def test_recall_counts_all_reference_turns_not_keyword_hit(self):
        result=benchmark.measures(['a','a','x'],['a','b'])
        self.assertEqual(result['recall10'],.5)
        self.assertEqual(result['hit10'],1)
        self.assertLess(result['ndcg10'],1)

    def test_mrr_and_ndcg_respect_rank_and_depth(self):
        result=benchmark.measures(['x','a'],['a'])
        self.assertEqual(result['mrr10'],.5)
        self.assertAlmostEqual(result['ndcg10'],1/__import__('math').log2(3))
        self.assertEqual(benchmark.measures([str(i) for i in range(10)]+['a'],['a'])['recall10'],0)

    @unittest.skipUnless(importlib.util.find_spec('numpy'),'numpy required for resampling')
    def test_bootstrap_uses_whole_chat_groups(self):
        rows=[{'id':str(i),'group':str(i//3),'rankings':{'new':['a'],'old':['z']}} for i in range(12)]
        gold={str(i):['a'] for i in range(12)}
        result=benchmark.bootstrap(rows,gold,'new','old',replicates=200)
        self.assertEqual(result['groups'],4)
        self.assertEqual(result['ci95'],[1,1])

    def test_frozen_source_mismatch_rejects_test_run(self):
        class Experiment: fingerprint={'source':'changed'}
        with self.assertRaises(ValueError):
            benchmark.source_check(Experiment(),{'source_files':{'source':'original'}})
