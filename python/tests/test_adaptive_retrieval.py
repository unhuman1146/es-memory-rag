import unittest

from moyuan.adaptive_retrieval import AdaptiveRetrievalController, FunctionBackend, RetrievalBudget


class AdaptiveRetrievalTests(unittest.TestCase):
    @staticmethod
    def backend(rows):
        return FunctionBackend(lambda query, limit=10: rows[:limit], name='fake')

    def test_simple_question_uses_hybrid(self):
        controller = AdaptiveRetrievalController({'hybrid': self.backend([
            {'id': 'm1', 'text': '我喜欢茶', 'score': .9}])})
        result = controller.retrieve('我喜欢什么？')
        self.assertEqual(result['plan'].strategy, 'hybrid')
        self.assertEqual(result['evidence'][0].id, 'm1')
        self.assertEqual(result['stop_reason'], 'retrieved')

    def test_graph_plan_falls_back_to_hybrid(self):
        controller = AdaptiveRetrievalController({
            'graph': self.backend([{'id': 'g', 'text': 'A 与 B 有关系', 'score': .4}]),
            'hybrid': self.backend([{'id': 'h', 'text': '来源证据', 'score': .8}]),
        }, budget=RetrievalBudget(max_rounds=2))
        result = controller.retrieve('A 和 B 为什么有关？')
        self.assertEqual(result['plan'].strategy, 'graph')
        self.assertGreaterEqual(len(result['evidence']), 1)

    def test_fine_grained_query_uses_colbert_when_available(self):
        controller = AdaptiveRetrievalController({
            'hybrid': self.backend([{'id': 'h', 'text': 'hybrid', 'score': .4}]),
            'colbert': self.backend([{'id': 'c', 'text': 'exact token evidence', 'score': .9}]),
        })
        result = controller.retrieve('请做逐字 token 匹配')
        self.assertEqual(result['plan'].strategy, 'colbert')
        self.assertEqual(result['evidence'][0].id, 'c')

    def test_verifier_can_force_bounded_iteration(self):
        class Verifier:
            def verify(self, query, evidence):
                return {'confidence': .1, 'verified': False}

        controller = AdaptiveRetrievalController({
            'hybrid': self.backend([{'id': 'm', 'text': '证据', 'score': .2}]),
            'verifier': Verifier(),
        }, budget=RetrievalBudget(max_rounds=2, min_confidence=.7))
        result = controller.retrieve('请比较 A 和 B', require_verification=True)
        self.assertLess(result['confidence'], .7)
        self.assertLessEqual(result['rounds'], 2)

    def test_budget_deduplicates_and_caps_evidence(self):
        rows = [
            {'id': 'same', 'text': 'old', 'score': .2},
            {'id': 'same', 'text': 'new', 'score': .8},
            {'id': 'other', 'text': 'other', 'score': .5},
        ]
        controller = AdaptiveRetrievalController({'hybrid': FunctionBackend(lambda query, limit=10: rows,
                                                                              name='fake')},
                                                  budget=RetrievalBudget(max_candidates=1))
        result = controller.retrieve('普通问题')
        self.assertEqual(len(result['evidence']), 1)
        self.assertEqual(result['evidence'][0].text, 'new')


if __name__ == '__main__':
    unittest.main()
