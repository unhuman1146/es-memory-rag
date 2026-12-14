"""Emotion extension contract and actual ChatPath gates; no trained model/API."""
import json
import sys
import unittest
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from adapters.emotion_vectors import (
    EmotionModelIdentity, EmotionTurn, EmotionInput, EmotionFeatures,
    MemoryEmotionFeatures, EmotionVectorBridge, encode_checked,
)
from adapters.context_pager import ContextPager
from test_chat_path import Base, NOW


IDENTITY = EmotionModelIdentity('test', 'emotion-double', 'checkpoint-1', 2, 'latent-v1')


def feature(**kwargs):
    values = dict(identity=IDENTITY, speaker_id='qq:10001', evidence_ids=('turn-1',),
                  vector=(1., 0.), confidence=.9)
    values.update(kwargs)
    return EmotionFeatures(**values)


class ContractTests(unittest.TestCase):
    def test_context_retains_attribution_and_only_human_can_be_target(self):
        human = EmotionTurn('turn-1', 'qq:10001', 'user', '真是服了')
        bot = EmotionTurn('reply-1', 'sisi', 'assistant', '怎么回事')
        self.assertEqual(EmotionInput((bot, human), 'turn-1').turns, (bot, human))
        for turns, target in (((bot, human), 'reply-1'), ((human, human), 'turn-1'), ((human,), 'absent')):
            with self.assertRaises(ValueError): EmotionInput(turns, target)

    def test_unknown_metrics_and_axes_do_not_become_neutral(self):
        result = feature(vector=None, confidence=None, axes=(('anger', None), ('irony', .8)))
        self.assertIsNone(result.valence)
        self.assertIsNone(result.arousal)
        self.assertIsNone(dict(result.axes)['anger'])
        self.assertIsNone(result.vector)

    def test_feature_validation_rejects_invalid_vectors_and_scores(self):
        cases = [dict(vector=v) for v in ((0, 0), (1,), (True, 1), (float('nan'), 1), (float('inf'), 1))]
        cases += [dict(confidence=-1), dict(valence=2), dict(arousal=True), dict(evidence_ids=()),
                  dict(axes=(('anger', 1.1),)), dict(axes=(('anger', .2), ('anger', .3)))]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError): feature(**kwargs)

    def test_same_dimension_does_not_make_different_models_compatible(self):
        for change in (dict(model='other'), dict(revision='checkpoint-2'),
                       dict(feature_schema='axes-v2'), dict(provider='other')):
            stored = MemoryEmotionFeatures('m', 1, feature(identity=replace(IDENTITY, **change)))
            bridge = EmotionVectorBridge(lambda mid, revision: stored, min_confidence=.5)
            self.assertEqual(bridge.compare(feature(), 'm', 1, 'qq:10001').status, 'incompatible_model')

    def test_dimension_is_declared_by_model_not_fixed_by_engine(self):
        space = replace(IDENTITY, dimension=3)
        stored = MemoryEmotionFeatures('m', 1, feature(identity=space, vector=(0, 1, 0)))
        bridge = EmotionVectorBridge(lambda mid, revision: stored, min_confidence=.5)
        context = feature(identity=space, vector=(0, 2, 0))
        self.assertAlmostEqual(bridge.compare(context, 'm', 1, 'qq:10001').similarity, 1)

    def test_cosine_is_bounded_and_zero_is_a_real_score(self):
        for vector, expected in (((2, 0), 1), ((0, 3), 0), ((-4, 0), -1)):
            stored = MemoryEmotionFeatures('m', 1, feature(vector=vector))
            bridge = EmotionVectorBridge(lambda mid, revision: stored, min_confidence=.5)
            result = bridge.compare(feature(), 'm', 1, 'qq:10001')
            self.assertEqual(result.status, 'ok')
            self.assertAlmostEqual(result.similarity, expected)

    def test_unusable_context_never_reads_memory_features(self):
        calls = []
        bridge = EmotionVectorBridge(lambda *args: calls.append(args), min_confidence=.5)
        cases = [(None, 'no_context'), (feature(confidence=None), 'unknown'),
                 (feature(vector=None), 'unknown'), (feature(confidence=.49), 'low_confidence'),
                 (feature(speaker_id='other'), 'speaker_mismatch')]
        for context, status in cases:
            self.assertEqual(bridge.compare(context, 'm', 1, 'qq:10001').status, status)
        self.assertEqual(calls, [])

    def test_missing_low_confidence_and_stale_features_are_explicit(self):
        cases = [(None, 'missing_features'),
                 (MemoryEmotionFeatures('m', 1, feature(confidence=.1)), 'low_confidence'),
                 (MemoryEmotionFeatures('m', 2, feature()), 'stale_revision'),
                 (MemoryEmotionFeatures('other', 1, feature()), 'stale_revision')]
        for record, status in cases:
            bridge = EmotionVectorBridge(lambda *args: record, min_confidence=.5)
            match = bridge.compare(feature(), 'm', 1, 'qq:10001')
            self.assertEqual(match.status, status)
            self.assertIsNone(match.similarity)

    def test_lookup_exception_does_not_leak_provider_details(self):
        def broken(*args): raise RuntimeError('private text and api-secret')
        match = EmotionVectorBridge(broken, min_confidence=.5).compare(feature(), 'm', 1, 'qq:10001')
        self.assertEqual(match.status, 'lookup_error')
        self.assertNotIn('secret', repr(match))

    def test_worker_wrapper_rejects_wrong_attribution_or_model(self):
        turns = (EmotionTurn('turn-1', 'qq:10001', 'user', '真是服了'),
                 EmotionTurn('reply-1', 'sisi', 'assistant', '怎么回事'))
        request = EmotionInput(turns, 'turn-1')
        class Encoder:
            def identity(self): return IDENTITY
            def encode(self, inputs): return self.outputs
        encoder = Encoder()
        for result in (feature(), None):
            encoder.outputs = [result]
            self.assertEqual(encode_checked(encoder, [request]), (result,))
        for outputs in ([], [feature(speaker_id='sisi')], [feature(evidence_ids=('reply-1',))],
                        [feature(identity=replace(IDENTITY, revision='old'))]):
            encoder.outputs = outputs
            with self.assertRaises(ValueError): encode_checked(encoder, [request])


class IntegrationTests(Base):
    def setUp(self):
        super().setUp()
        self.looked = []
        self.vectors = {}
        self.bridge = EmotionVectorBridge(self.lookup, min_confidence=.5)
        # Exercise the same post-rerank floor as the hybrid path without jieba.
        self.adapter.relevance_stage = 'rerank'
        self.adapter.rerank_min_relevance = .5
        self.reranker.rerank = lambda query, docs: [
            {'index': i, 'score': .49 if 'event-low' in doc else .8} for i, doc in enumerate(docs)]

    def lookup(self, mid, revision):
        self.looked.append(mid)
        if mid not in self.vectors: return None
        return MemoryEmotionFeatures(mid, revision, feature(vector=self.vectors[mid]))

    def seed(self, mid, **kwargs):
        self.index(eid='event-' + mid, mid=mid, **kwargs)
        self.vectors[mid] = (1., 0.)

    def signature(self, report):
        return [(c['memory_id'], c['score']) for c in report['injected']]

    def test_disabled_and_absent_context_preserve_original_scores(self):
        self.seed('a')
        base = self.ask()
        disabled = self.ask(emotion_context=feature())
        missing = self.ask(path=self.path(emotion_vectors=self.bridge))
        self.assertEqual(self.signature(base), self.signature(disabled))
        self.assertEqual(self.signature(base), self.signature(missing))
        self.assertEqual(self.looked, [])

    def test_valid_emotion_changes_only_final_order_via_engine_formula(self):
        self.seed('a'); self.seed('z')
        self.vectors['a'] = (-1., 0.)
        report = self.ask(path=self.path(emotion_vectors=self.bridge), emotion_context=feature())
        self.assertEqual([c['memory_id'] for c in report['injected']], ['z', 'a'])
        for c in report['injected']:
            self.assertAlmostEqual(c['score'], self.engine.rank_score(.8, c['weight'], c['mood_similarity']))
        self.assertNotIn('vector', report['block'])

    def test_low_relevance_private_and_sensitive_memories_never_reach_lookup(self):
        self.seed('allowed'); self.seed('low', weight=89)
        self.seed('private', visibility='private', sender='other')
        self.seed('sensitive', emotion={'sensitive': True})
        report = self.ask(path=self.path(emotion_vectors=self.bridge), emotion_context=feature())
        self.assertEqual(self.looked, ['allowed'])
        self.assertEqual([c['memory_id'] for c in report['injected']], ['allowed'])

    def test_authority_is_rechecked_after_feature_lookup(self):
        self.seed('a')
        def changed(mid, revision):
            self.engine.db.execute('UPDATE memories SET visibility=?,owner=? WHERE id=?', ('private', 'other', mid))
            self.engine.db.commit()
            return MemoryEmotionFeatures(mid, revision, feature())
        bridge = EmotionVectorBridge(changed, min_confidence=.5)
        report = self.ask(path=self.path(emotion_vectors=bridge), emotion_context=feature())
        self.assertEqual(report['injected'], [])

    def test_feature_failure_falls_back_without_rewriting_memory(self):
        self.seed('a', emotion={'valence': .5, 'arousal': .8, 'confidence': .9})
        before = dict(self.engine.row('a'))
        base = self.ask()
        def broken(*args): raise RuntimeError('private-payload')
        bridge = EmotionVectorBridge(broken, min_confidence=.5)
        report = self.ask(path=self.path(emotion_vectors=bridge), emotion_context=feature())
        self.assertEqual(self.signature(base), self.signature(report))
        self.assertEqual(dict(self.engine.row('a')), before)
        self.assertNotIn('private-payload', json.dumps(report))

    def test_context_is_per_call_and_never_reused_for_next_turn(self):
        self.seed('a'); self.seed('z')
        self.vectors['a'] = (-1., 0.)
        path = self.path(emotion_vectors=self.bridge)
        self.ask(path=path, emotion_context=feature())
        self.looked.clear()
        next_report = self.ask(path=path)
        self.assertEqual(self.signature(next_report), self.signature(self.ask()))
        self.assertEqual(self.looked, [])

    def test_pager_and_supplement_forward_explicit_emotion_context(self):
        self.seed('a')
        path = self.path(emotion_vectors=self.bridge)
        frame = ContextPager(acl=lambda *args: True).prepare(system='', ledger='', current='奶茶',
            history=[], requester='qq:10001', scope='test', path=path, emotion_context=feature())
        self.assertEqual(frame.memory_report['emotion']['matches'], {'ok': 1})
        report = path.recall('奶茶', requester='qq:10001', emotion_context=feature())
        self.assertEqual(report['emotion']['matches'], {'ok': 1})


if __name__ == '__main__': unittest.main(verbosity=2)
