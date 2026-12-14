import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from moyuan import MemoryService, HumanMessage
from moyuan.contracts import stable_id
from moyuan.curator import OpenAICompatibleCurator
from moyuan.state import empty_state, update_state, mood_at, observe_mood


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / 'memory.db'
        self.now = 1794096000.0
        self.service = MemoryService(self.path, clock=lambda: self.now)
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(self.service.shutdown)
        self.counter = 0

    def message(self, text, author='alice', scope='private', event=None):
        self.counter += 1
        return HumanMessage(event or str(self.counter), scope, author, text, self.now + self.counter)

    def ingest(self, text, **kwargs):
        msg = self.message(text, **kwargs)
        return msg, self.service.ingest(msg)

    def rows(self, query='SELECT * FROM memories', args=()):
        with self.service.store.engine() as engine:
            return [dict(r) for r in engine.db.execute(query, args)]

    def test_queue_survives_restart_without_reply(self):
        self.ingest('我喜欢猫')
        again = MemoryService(self.path, clock=lambda: self.now)
        self.assertEqual(again.drain(), 1)
        self.assertIn('猫', again.context('private', 'alice', '喜欢猫').text)

    def test_same_text_and_transport_id_do_not_cross_users_or_channels(self):
        for author, scope in [('alice', 'dm'), ('bob', 'dm'), ('alice', 'group')]:
            self.ingest('我喜欢茶', author=author, scope=scope, event='same-id')
        self.service.drain()
        self.assertEqual(len(self.rows()), 3)
        self.assertEqual(len({r['owner'] for r in self.rows()}), 3)

    def test_duplicate_suppressed_and_later_human_reminder_reinforces(self):
        msg, result = self.ingest('我喜欢茶')
        self.assertEqual(self.service.ingest(msg)['status'], 'duplicate')
        self.ingest('我喜欢茶')
        self.service.drain()
        self.assertEqual(len(self.rows()), 1)
        before = self.rows()[0]['weight']
        self.now += 300
        self.ingest('我喜欢茶')
        self.service.drain()
        self.assertGreater(self.rows()[0]['weight'], before)
        self.assertEqual(self.rows()[0]['revision'], 2)

    def test_many_preferences_and_single_value_correction(self):
        for text in ('我喜欢茶', '我喜欢咖啡', '我住在北京', '我现在住在上海'):
            self.ingest(text)
        self.service.drain()
        active = self.rows("SELECT * FROM memories WHERE profile!='archived'")
        self.assertEqual(len(active), 3)
        text = self.service.context('private', 'alice', '常住').text
        self.assertIn('上海', text)
        self.assertNotIn('北京', text)

    def test_negated_preference_supersedes_same_object_only(self):
        for text in ('我喜欢茶', '我喜欢咖啡', '我不喜欢茶'):
            self.ingest(text)
        self.service.drain()
        active = self.rows("SELECT * FROM memories WHERE profile!='archived'")
        self.assertEqual(len(active), 2)
        self.assertTrue(any(json.loads(r['facts'])[0]['negated'] for r in active))

    def test_private_context_and_cache_isolation(self):
        self.ingest('我喜欢保密的蓝色房子')
        self.service.drain()
        self.assertIn('蓝色房子', self.service.context('private', 'alice', '蓝色房子').text)
        for scope, author in [('private', 'bob'), ('group', 'alice')]:
            self.assertNotIn('蓝色房子', self.service.context(scope, author, '蓝色房子').text)

    def test_assistant_archive_not_human_evidence(self):
        self.service.archive_reply('private', 'alice', 'reply', '我喜欢毒蘑菇。我们和好了。')
        self.service.drain()
        self.assertEqual(self.rows(), [])
        self.assertNotIn('毒蘑菇', self.service.context('private', 'alice', '毒蘑菇').text)

    def test_relationship_target_negation_and_quoted_speech(self):
        state = empty_state()
        for text in ('我对老板很生气', '我不讨厌你', '他说“我对你很生气”', '我原谅你了吗'):
            self.assertEqual(update_state(state, text), state)
        changed = update_state(state, '我对你很生气')
        self.assertTrue(changed['relationship']['open_tension'])
        self.assertEqual(update_state(changed, '我原谅你了')['relationship']['open_tension'], '')

    def test_state_persists_before_curator_and_after_maintenance(self):
        self.ingest('以后叫我小鱼。不要主动提父亲病情。待跟进：周五复查。当前任务：复习数学')
        self.assertIn('小鱼', self.service.context('private', 'alice', '好').text)
        self.service.drain()
        self.now += 365 * 86400
        self.service.maintain(force=True)
        text = self.service.context('private', 'alice', '好').text
        for part in ('小鱼', '父亲病情', '周五复查', '复习数学'):
            self.assertIn(part, text)

    def test_veto_filters_memory_and_exact_release(self):
        self.ingest('记住：父亲病情的秘密代号是海鸥')
        self.ingest('不要主动提父亲病情')
        self.service.drain()
        self.assertNotIn('海鸥', self.service.context('private', 'alice', '父亲病情').text)
        self.assertIn('海鸥', self.service.context('private', 'alice', '父亲病情', proactive=False).text)
        self.ingest('父亲病情可以聊了')
        self.assertIn('海鸥', self.service.context('private', 'alice', '父亲病情').text)

    def test_all_veto_also_blocks_explicit_recall(self):
        self.ingest('记住：父亲病情代号海鸥')
        self.ingest('不要再提父亲病情')
        self.service.drain()
        self.assertNotIn('海鸥', self.service.context('private', 'alice', '父亲病情', proactive=False).text)

    def test_overflow_blocks_and_human_release_recovers_without_losing_veto(self):
        topics = [f'事件{i}' + '甲乙丙丁戊己庚辛壬癸' * 4 for i in range(12)]
        for topic in topics:
            self.ingest('不要主动提' + topic)
        self.assertEqual(self.service.context('private', 'alice', '你好').mode, 'state-blocked')
        for topic in topics[:-1]:
            self.ingest(topic + '可以聊了')
        context = self.service.context('private', 'alice', '你好')
        self.assertNotEqual(context.mode, 'state-blocked')
        self.assertIn(topics[-1], context.text)

    def test_mood_is_bounded_decays_and_does_not_reconcile_conflict(self):
        mood = observe_mood('我很生气', None, self.now)
        before, after = mood_at(mood, self.now), mood_at(mood, self.now + 6 * 3600)
        self.assertAlmostEqual(after['valence'], before['valence'] / 2)
        for key in ('arousal', 'energy', 'stress'):
            self.assertTrue(0 <= after[key] <= 1)
        self.assertFalse(mood_at(None, self.now)['known'])
        self.ingest('我对你很生气')
        self.now += 86400 * 10
        self.assertIn('我对你很生气', self.service.context('private', 'alice', '你好').text)

    def test_emotion_snapshot_immutable(self):
        self.ingest('我很生气。记住：这次考试的经历')
        self.service.drain()
        first = json.loads(self.rows()[0]['emotion'])['snapshot']
        self.assertEqual(first['valence'], -.6)
        self.now += 3600
        self.service.maintain(force=True)
        self.assertEqual(json.loads(self.rows()[0]['emotion'])['snapshot'], first)

    def test_delivery_only_current_revision_and_idempotent(self):
        self.ingest('我喜欢茶')
        self.service.drain()
        context = self.service.context('private', 'alice', '喜欢茶')
        before = self.rows()[0]['weight']
        self.service.archive_reply('private', 'alice', 'r', '我记得你喜欢茶')
        self.assertEqual(self.rows()[0]['weight'], before)
        self.assertFalse(self.service.delivered('private', 'bob', context.receipt, 'r'))
        self.assertTrue(self.service.delivered('private', 'alice', context.receipt, 'r'))
        self.assertGreater(self.rows()[0]['weight'], before)
        self.assertFalse(self.service.delivered('private', 'alice', context.receipt, 'r'))

    def test_stale_receipt_cannot_revive_corrected_memory(self):
        self.ingest('我住在北京')
        self.service.drain()
        receipt = self.service.context('private', 'alice', '常住').receipt
        self.ingest('我住在上海')
        self.service.drain()
        self.service.delivered('private', 'alice', receipt, 'reply')
        self.assertEqual(len(self.rows("SELECT * FROM memories WHERE profile!='archived'")), 1)
        self.assertNotIn('北京', self.service.context('private', 'alice', '常住').text)

    def test_forget_scrubs_raw_state_and_does_not_replay(self):
        msg, _ = self.ingest('记住：我的私人密语是青鸟')
        self.service.drain()
        self.service.archive_reply('private', 'alice', 'r', '青鸟')
        self.service.forget('private', 'alice')
        self.assertEqual(self.service.ingest(msg)['status'], 'duplicate')
        self.service.drain()
        self.assertNotIn('青鸟', self.service.context('private', 'alice', '青鸟').text)
        for row in self.rows('SELECT payload,proposal FROM my_inbox'):
            self.assertNotIn('青鸟', str(row))
        self.assertEqual(self.rows('SELECT * FROM my_turns'), [])

    def test_model_proposal_requires_operator_review(self):
        class Proposed:
            requires_review = True
            def extract(_, message):
                return [{'predicate': '喜欢', 'object': '茶', 'negated': False, 'evidence': message.text}]
        self.service.curator = Proposed()
        msg, _ = self.ingest('我喜欢茶')
        self.service.drain()
        self.assertEqual(self.rows(), [])
        self.assertEqual(self.service.status()['queue'], {'review': 1})
        self.assertTrue(self.service.approve(msg.key))
        self.service.drain()
        self.assertEqual(len(self.rows()), 1)

    def test_bad_curator_goes_to_dead_letter_not_silent_success(self):
        class Bad:
            def extract(_, message):
                return [{'predicate': '喜欢', 'object': '不存在', 'negated': False, 'evidence': '杜撰'}]
        self.service.curator = Bad()
        self.ingest('我喜欢茶')
        self.service.drain()
        self.assertEqual(self.service.status()['queue'], {'dead': 1})
        self.assertEqual(self.rows(), [])

    def test_forget_during_model_request_cannot_resurrect(self):
        entered, release = threading.Event(), threading.Event()
        class Slow:
            def extract(_, message):
                entered.set()
                release.wait(5)
                return [{'predicate': '喜欢', 'object': '茶', 'negated': False, 'evidence': message.text}]
        self.service.curator = Slow()
        self.ingest('我喜欢茶')
        thread = threading.Thread(target=self.service.process_one)
        thread.start()
        self.assertTrue(entered.wait(5))
        self.service.forget('private', 'alice')
        release.set()
        thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertEqual(self.rows(), [])

    def test_recover_expired_worker_lease(self):
        self.ingest('我喜欢茶')
        with self.service.store.engine() as engine:
            with engine.db:
                engine.db.execute("UPDATE my_inbox SET status='processing',lease=?,token='crashed'", (self.now - 1,))
        self.service.drain()
        self.assertEqual(len(self.rows()), 1)

    def test_global_worker_lease_keeps_processing_in_order(self):
        self.ingest('我住在北京')
        self.ingest('我住在上海')
        with self.service.store.engine() as engine:
            with engine.db:
                first = engine.db.execute('SELECT key FROM my_inbox ORDER BY at LIMIT 1').fetchone()[0]
                engine.db.execute("UPDATE my_inbox SET status='processing',lease=? WHERE key=?", (self.now + 120, first))
        other = MemoryService(self.path, clock=lambda: self.now)
        self.assertFalse(other.process_one())
        self.assertEqual(self.rows(), [])
        self.now += 121
        other.drain()
        self.assertIn('上海', other.context('private', 'alice', '常住').text)
        self.assertNotIn('北京', other.context('private', 'alice', '常住').text)

    def test_current_state_provenance_does_not_move_on_neutral_turn(self):
        msg, _ = self.ingest('我很生气')
        first = self.rows('SELECT * FROM my_state')[0]
        self.ingest('今天讨论一下天气')
        second = self.rows('SELECT * FROM my_state')[0]
        self.assertEqual(first['revision'], second['revision'])
        self.assertEqual(json.loads(second['mood'])['source'], msg.key)

    def test_distances_require_explicit_evidence(self):
        self.assertEqual(update_state(empty_state(), '我们是朋友')['relationship']['distance'], '熟悉')
        self.assertEqual(update_state(empty_state(), '你应该猜到我们是朋友')['relationship']['distance'], '未设定')

    def test_installed_package_uses_engine_timezone_not_ambient_import(self):
        self.ingest('我喜欢茶')
        self.service.drain()
        with patch('moyuan.scripts.memory_engine.local_day', return_value='2099-01-02'):
            self.assertIn('2099-01-02', self.service.context('private', 'alice', '喜欢茶').text)

    def test_curator_http_body_encoded_once(self):
        msg = self.message('我喜欢茶')
        captured = []
        class Response:
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def read(self, size):
                return json.dumps({'choices': [{'message': {'content': '{"facts":[]}'}}]}).encode()
        def transport(req, timeout):
            captured.append(json.loads(req.data))
            return Response()
        with patch('urllib.request.urlopen', transport):
            self.assertEqual(OpenAICompatibleCurator('https://example.test/v1', 'model', 'test').extract(msg), [])
        self.assertIsInstance(captured[0], dict)
        self.assertEqual(captured[0]['messages'][1]['content'], '我喜欢茶')

    def test_scope_adapter_filters_before_external_reranker(self):
        self.ingest('我喜欢秘密茶', author='bob')
        self.service.drain()
        row = self.rows()[0]
        seen = []
        class Backend:
            require_rerank = False
            def search(_, *args, **kwargs):
                return [dict(memory_id=row['id'], revision=row['revision'], relevance=1, text='秘密茶', weight=50)]
            def rerank(_, query, candidates):
                seen.extend(candidates)
                return {'status': 'ok', 'candidates': candidates}
        self.service.adapter_factory = lambda engine: Backend()
        context = self.service.context('private', 'alice', '秘密茶')
        self.assertEqual(seen, [])
        self.assertNotIn('秘密茶', context.text)
