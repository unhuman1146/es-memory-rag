"""Counterexamples from the 2.2 review: budgets, policy and failure routing."""
import unittest

from moyuan.adaptive_retrieval import AdaptiveRetrievalController, FunctionBackend, RetrievalBudget


def backend(rows):
    return FunctionBackend(lambda query, limit=10: rows)


class AdaptiveBoundaryTests(unittest.TestCase):
    def test_oversized_first_candidate_does_not_escape_budget(self):
        ctl = AdaptiveRetrievalController({'hybrid': backend([
            {'id': 'huge', 'text': 'x' * 101, 'score': 1},
            {'id': 'fits', 'text': 'bounded evidence', 'score': .9}])},
            budget=RetrievalBudget(max_evidence_chars=100))
        result = ctl.retrieve('lookup')
        self.assertEqual([e.id for e in result['evidence']], ['fits'])
        self.assertLessEqual(sum(len(e.text) for e in result['evidence']), 100)

    def test_failed_graph_really_calls_hybrid_even_if_iterative_exists(self):
        calls = []
        def fail(query, limit=10):
            calls.append('graph')
            raise RuntimeError('offline')
        def fallback(query, limit=10):
            calls.append('hybrid')
            return [{'id': 'ok', 'text': 'evidence', 'score': .9}]
        ctl = AdaptiveRetrievalController({'graph': FunctionBackend(fail),
            'hybrid': FunctionBackend(fallback), 'iterative': FunctionBackend(fail)},
            budget=RetrievalBudget(max_rounds=2))
        result = ctl.retrieve('relationship')
        self.assertEqual(calls, ['graph', 'hybrid'])
        self.assertEqual([t['strategy'] for t in result['trace']], ['graph', 'hybrid'])
        self.assertEqual(result['plan'].strategy, 'graph')
        self.assertEqual(result['stop_reason'], 'retrieved')

    def test_missing_backend_trace_records_actual_fallback(self):
        ctl = AdaptiveRetrievalController({'local': backend([{'id': 'a', 'text': 'evidence', 'score': 1}])})
        result = ctl.retrieve('relationship')
        self.assertEqual(result['trace'][0]['strategy'], 'local')
        self.assertEqual(result['trace'][0]['requested_strategy'], 'graph')

    def test_specialized_hybrid_local_recovery_shares_one_budget(self):
        def fail(query, limit=10):
            raise RuntimeError('unavailable')
        backends = {'graph': FunctionBackend(fail), 'hybrid': FunctionBackend(fail),
                    'local': backend([{'id': 'local', 'text': 'evidence', 'score': .9}])}
        result = AdaptiveRetrievalController(backends).retrieve('relationship')
        self.assertEqual([t['strategy'] for t in result['trace']], ['graph', 'hybrid', 'local'])
        self.assertEqual(result['rounds'], 3)
        self.assertEqual(result['stop_reason'], 'retrieved')
        bounded = AdaptiveRetrievalController(backends, budget=RetrievalBudget(max_rounds=2)).retrieve('relationship')
        self.assertEqual(bounded['rounds'], 2)
        self.assertEqual(bounded['evidence'], [])
        self.assertEqual(bounded['stop_reason'], 'backend-error')

    def test_provenance_survives_normalisation(self):
        row = {'id': 'a', 'text': 'evidence', 'score': 1, 'memory_id': 'memory-a',
               'revision': 3, 'owner': 'alice', 'scope': 'dm', 'source_ids': ['s1']}
        ctl = AdaptiveRetrievalController({'hybrid': backend([row])})
        metadata = ctl.retrieve('lookup')['evidence'][0].metadata
        for key in ('memory_id', 'revision', 'owner', 'scope', 'source_ids'):
            self.assertEqual(metadata[key], row[key])

    def test_conflicting_provenance_is_rejected(self):
        ctl = AdaptiveRetrievalController({'hybrid': backend([
            {'id': 'a', 'text': 'evidence', 'revision': 2, 'metadata': {'revision': 1}}])})
        result = ctl.retrieve('lookup')
        self.assertFalse(result['evidence'])
        self.assertEqual(result['stop_reason'], 'backend-error')

    def test_invalid_verifier_outputs_never_succeed(self):
        class Verifier:
            def verify(self, query, evidence):
                return self.value
        verifier = Verifier()
        ctl = AdaptiveRetrievalController({'hybrid': backend([
            {'id': 'a', 'text': 'evidence', 'score': 1}]), 'verifier': verifier})
        for confidence, flag in ((float('nan'), True), (float('inf'), True),
                                 (-.1, True), (1.1, True), ('1', True),
                                 (True, True), (1, 'false'), (1, 1)):
            with self.subTest(confidence=confidence, flag=flag):
                verifier.value = {'confidence': confidence, 'verified': flag}
                result = ctl.retrieve('lookup')
                self.assertFalse(result['verified'])
                self.assertEqual(result['confidence'], 0)
                self.assertEqual(result['stop_reason'], 'verification-error')

    def test_empty_evidence_cannot_be_verified(self):
        class Verifier:
            def verify(self, query, evidence):
                return {'confidence': 1, 'verified': True}
        result = AdaptiveRetrievalController({'hybrid': backend([]),
            'verifier': Verifier()}).retrieve('lookup', require_verification=True)
        self.assertFalse(result['verified'])
        self.assertEqual(result['confidence'], 0)

    def test_policy_runs_before_verifier_and_refiner(self):
        seen = []
        class Backend:
            def search(self, query, limit=10):
                return [{'id': 'secret', 'text': 'private', 'score': 1},
                        {'id': 'public', 'text': 'safe', 'score': .1}]
            def refine_query(self, query, evidence, round_no):
                seen.extend(e.id for e in evidence)
                return query
        class Verifier:
            def verify(self, query, evidence):
                seen.extend(e.id for e in evidence)
                return {'confidence': .1, 'verified': False}
        result = AdaptiveRetrievalController({'hybrid': Backend(), 'verifier': Verifier()},
            evidence_filter=lambda e: e if e.id == 'public' else None).retrieve('lookup')
        self.assertTrue(seen)
        self.assertNotIn('secret', seen)
        self.assertEqual([e.id for e in result['evidence']], ['public'])

    def test_final_policy_recheck_revokes_verified_evidence(self):
        allowed = True
        class Verifier:
            def verify(self, query, evidence):
                nonlocal allowed
                allowed = False
                return {'confidence': 1, 'verified': True}
        result = AdaptiveRetrievalController({'hybrid': backend([
            {'id': 'a', 'text': 'evidence', 'score': 1}]), 'verifier': Verifier()},
            evidence_filter=lambda e: e if allowed else None).retrieve('lookup')
        self.assertEqual(result['evidence'], [])
        self.assertFalse(result['verified'])
        self.assertEqual(result['stop_reason'], 'policy-changed')

    def test_policy_failure_never_falls_back_around_policy(self):
        def broken_filter(e):
            raise RuntimeError('policy store offline')
        ctl = AdaptiveRetrievalController({'hybrid': backend([
            {'id': 'a', 'text': 'evidence', 'score': 1}])}, evidence_filter=broken_filter)
        result = ctl.retrieve('lookup')
        self.assertEqual(result['evidence'], [])
        self.assertEqual(result['stop_reason'], 'policy-error')

    def test_revoked_during_verification_never_reaches_refiner(self):
        allowed, seen = True, []
        class Backend:
            def search(self, query, limit=10):
                return [{'id': 'a', 'text': 'now revoked', 'score': .1}]
            def refine_query(self, query, evidence, round_no):
                seen.extend(e.id for e in evidence)
                return query
        class Verifier:
            def verify(self, query, evidence):
                nonlocal allowed
                allowed = False
                return {'confidence': .1, 'verified': False}
        result = AdaptiveRetrievalController({'hybrid': Backend(), 'verifier': Verifier()},
            evidence_filter=lambda e: e if allowed else None).retrieve('lookup')
        self.assertEqual(seen, [])
        self.assertEqual(result['evidence'], [])

    def test_weak_unverified_evidence_does_not_short_circuit_threshold(self):
        ctl = AdaptiveRetrievalController({'hybrid': backend([
            {'id': 'a', 'text': 'weak', 'score': .1}])}, budget=RetrievalBudget(max_rounds=2))
        result = ctl.retrieve('lookup')
        self.assertEqual(result['rounds'], 2)
        self.assertEqual(result['stop_reason'], 'insufficient-confidence')

    def test_missing_required_verifier_is_explicit(self):
        ctl = AdaptiveRetrievalController({'hybrid': backend([
            {'id': 'a', 'text': 'evidence', 'score': 1}])})
        result = ctl.retrieve('lookup', require_verification=True)
        self.assertFalse(result['verified'])
        self.assertEqual(result['stop_reason'], 'verification-unavailable')

    def test_bad_limits_rejected_without_backend_calls(self):
        def should_not_run(*args, **kwargs):
            self.fail('invalid limit reached backend')
        ctl = AdaptiveRetrievalController({'hybrid': FunctionBackend(should_not_run)})
        for value in (0, -1, True, 1.2, '2'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                ctl.retrieve('lookup', limit=value)

    def test_refiner_failure_is_bounded_and_reported(self):
        class Backend:
            def search(self, query, limit=10):
                return [{'id': 'a', 'text': 'weak', 'score': .1}]
            def refine_query(self, *args):
                raise RuntimeError('secret connection details')
        result = AdaptiveRetrievalController({'hybrid': Backend()}).retrieve('lookup')
        self.assertEqual(result['stop_reason'], 'refinement-error')
        self.assertEqual(result['rounds'], 1)
        self.assertNotIn('secret connection', str(result))

