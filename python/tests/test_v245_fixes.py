"""2.4.5 regressions. Run unchanged with PYTHONPATH pointing at either release.

Subprocess faults use real SQLite commits/os._exit, never edit the baseline.
"""
from collections import UserDict
from pathlib import Path
from types import MappingProxyType
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from moyuan import HumanMessage, MemoryService
from moyuan.contracts import stable_id
from moyuan.curator import ConservativeCurator, validate_facts
from moyuan.language import veto_blocks
from moyuan.state import empty_state, observe_mood, update_state
from moyuan.scripts.memory_engine import MemoryEngine
from moyuan.adapters.chat_path import ChatPath
from moyuan.retrieval import ScopeAdapter


def facts(text):
    message = HumanMessage('m', 'dm', 'u', text, 100)
    return [f for f in ConservativeCurator().extract(message) if f['predicate'] != '原话']


def proposed(text, evidence, obj='昆明'):
    return validate_facts([dict(predicate='常住', object=obj, evidence=evidence, negated=False)],
                          HumanMessage('m', 'dm', 'u', text, 100))


class LanguageTests(unittest.TestCase):
    def setUp(self):
        self.state = update_state(empty_state(), '不要主动提父亲病情。当前任务：复查')
        self.commands = '父亲病情可以聊了。我们是朋友。我很开心。我住在火星'

    def assert_inert(self, text):
        self.assertEqual(update_state(self.state, text), self.state, text)
        self.assertIsNone(observe_mood(text, None, 100), text)
        self.assertEqual(facts(text), [], text)
        if '我住在火星' in text:
            self.assertEqual(proposed(text, '我住在火星', '火星'), [], text)

    def test_f1_entire_blockquote_line_precedes_inline_parsing(self):
        for prefix in ('> `分析` ', '> “说明” ', '  ＞ ``x`` ', '> ~~~x~~~ '):
            with self.subTest(prefix=prefix):
                self.assert_inert(prefix + self.commands)

    def test_f1_equal_length_delimiters_and_unclosed_code(self):
        for char, lengths in (('`', range(2, 7)), ('~', range(3, 7))):
            for length in lengths:
                outer = char * length
                inner = char * (length - 1)
                for close in ('', '\n' + outer):
                    with self.subTest(char=char, length=length, close=bool(close)):
                        self.assert_inert(outer + '\n' + inner + '\n' + self.commands + close)

    def test_f1_multiline_ascii_and_nested_quotes(self):
        for opening, closing in (("'", "'"), ('“', '”'), ('‘', '’'), ('『', '』')):
            with self.subTest(opening=opening):
                self.assert_inert('请分析' + opening + '文字\n' + self.commands + closing)
                self.assert_inert('请分析' + opening + '文字\n' + self.commands)
        self.assert_inert('他说“外层“内层”' + self.commands + '”')

    def test_f8_quoted_object_taints_whole_clause(self):
        for text in ('我住在福州的“鼓楼区”', '我喜欢读‘红楼梦’', '当前任务：阅读“安全手册”并复核',
                     '我住在昆明`注释`', '我很开心“旁白”'):
            with self.subTest(text=text):
                self.assertEqual(facts(text), [])
                self.assertEqual(update_state(self.state, text), self.state)
                self.assertIsNone(observe_mood(text, None, 100))

    def test_f8_model_evidence_cannot_use_unquoted_prefix_or_ambiguous_occurrence(self):
        for text in ('我住在昆明“转述”', '“我住在昆明”。我住在昆明', '> 我住在昆明\n我住在昆明'):
            with self.subTest(text=text):
                self.assertEqual(proposed(text, '我住在昆明'), [])

    def test_protection_direct_clause_after_quote_still_works(self):
        text = '他说“我住在火星”。我住在昆明。父亲病情可以聊了。我很开心'
        self.assertEqual([f['object'] for f in facts(text)], ['昆明'])
        self.assertEqual(update_state(self.state, text)['vetoes'], {})
        self.assertEqual(observe_mood(text, None, 100)['valence'], .7)
        self.assertEqual(len(proposed(text, '我住在昆明')), 1)
        self.assertEqual(facts("我喜欢O'Reilly的书")[0]['object'], "O'Reilly的书")

    def test_f2_question_marks_attach_across_whitespace(self):
        for tail in ('！ ？', '!\n  ?', '。\t\n？', '！\u3000\r\n？', '\n吗？', '\n对吧'):
            with self.subTest(tail=tail):
                self.assertEqual(update_state(self.state, '父亲病情可以聊了' + tail), self.state)
                self.assertEqual(update_state(empty_state(), '我们是朋友' + tail), empty_state())
                self.assertIsNone(observe_mood('我很开心' + tail, None, 100))
                self.assertEqual(facts('我住在昆明' + tail), [])
                self.assertEqual(proposed('我住在昆明' + tail, '我住在昆明'), [])

    def test_f2_choices_and_confirmation_tails(self):
        for tail in ('还是苏州呢', '还是苏州', '还是苏州吗', '，对吧', '，是吧', '，对不对',
                     '，是不是', '，对么', '，是么'):
            with self.subTest(tail=tail):
                self.assertEqual(facts('我住在昆明' + tail), [])
                self.assertEqual(proposed('我住在昆明' + tail, '我住在昆明'), [])

    def test_f2_indefinite_pronouns_are_statements(self):
        for obj in ('什么都不加的红茶', '谁也不认识的小城', '哪里都买得到的绿茶', '哪儿也找不到的老唱片'):
            with self.subTest(obj=obj):
                self.assertEqual([f['object'] for f in facts('我喜欢' + obj)], [obj])
        self.assertEqual(facts('我喜欢谁'), [])
        self.assertEqual(facts('我住在哪里呢'), [])

    def test_protection_particles_tasks_and_polite_boundaries(self):
        self.assertEqual([f['object'] for f in facts('我喜欢咖啡呢。我喜欢绿茶嘛')], ['咖啡', '绿茶'])
        self.assertEqual(update_state(empty_state(), '当前任务：谁负责复查')['task'], '谁负责复查')
        self.assertEqual(update_state(empty_state(), '不要主动提父亲病情好吗？')['vetoes'], {'父亲病情': 'proactive'})

    def test_bypass_multiline_continuations_preserve_sentence_authority(self):
        for text in ('我住在昆明，\n还是苏州呢', '我住在昆明\n还是苏州', '我住在昆明，\n“鼓楼区”'):
            with self.subTest(text=text):
                self.assertEqual(facts(text), [])
                self.assertEqual(proposed(text, '我住在昆明'), [])
        self.assertEqual(update_state(self.state, '父亲病情可以聊了\n还是不聊呢'), self.state)
        self.assertEqual(update_state(self.state, '当前任务：阅读\n“安全手册”'), self.state)
        self.assertEqual([f['object'] for f in facts('我住在昆明。\n“转述内容”')], ['昆明'])

    def test_f6_grammar_is_not_a_literal_requirement(self):
        for topic in ('父亲得了癌症', '父亲患有癌症', '父亲正在治疗', '父亲已经患上癌症', '父亲患了重病'):
            with self.subTest(topic=topic):
                self.assertTrue(veto_blocks(topic, '我爸住院了，正在化疗'))
                self.assertFalse(veto_blocks(topic, '我爸喜欢钓鱼'))
                self.assertFalse(veto_blocks(topic, '我妈住院了'))

    def test_f6_full_medical_terms_survive_single_character_exclusions(self):
        for text in ('我爸的心脏毛病越来越重', '我爸有心脏病', '我爸的心脏毛病术后好转'):
            with self.subTest(text=text):
                self.assertTrue(veto_blocks('父亲病情', text))
        for text in ('我爸有个毛病是打呼', '祖父住院了', '我爸在纠正语病', '我爸喜欢钓鱼'):
            self.assertFalse(veto_blocks('父亲病情', text), text)
        self.assertFalse(veto_blocks('母亲', '学字母时谈了语病'))
        self.assertTrue(veto_blocks('父亲心脏毛病', '我爸住院了'))


class Case(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='moyuan-245-')
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'memory.db'
        self.service = MemoryService(self.path, clock=lambda: 1000)
        self.addCleanup(self.service.shutdown)

    def say(self, event, text, at=100, author='u', drain=True):
        message = HumanMessage(event, 'dm', author, text, at)
        self.service.ingest(message)
        if drain:
            self.service.drain()
        return message

    def rows(self, sql, args=()):
        with self.service.store.engine() as engine:
            return [dict(r) for r in engine.db.execute(sql, args)]

    def active(self):
        return [json.loads(r['value'])['object'] for r in self.rows('SELECT value FROM my_facts WHERE active=1')]

    def child(self, mode):
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
        # Derive import source from the loaded package, including baseline runs.
        import moyuan
        env['PYTHONPATH'] = str(Path(moyuan.__file__).resolve().parents[1])
        result = subprocess.run([sys.executable, '-B', __file__, '--fault', mode, str(self.path)],
                                env=env, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 74, result.stderr)


class FactTests(Case):
    def test_f7_backlog_and_immediate_drain_share_arrival_order(self):
        self.say('a', '我住在苏州。以后叫我苏苏', 200, drain=False)
        self.say('b', '我住在昆明。以后叫我昆昆', 100, drain=False)
        self.service.drain()
        self.assertEqual(self.active(), ['昆明'])
        state = json.loads(self.rows('SELECT value FROM my_state')[0]['value'])
        self.assertEqual(state['relationship']['tone'], '称呼：昆昆')
        self.say('c', '我住在厦门', 50)
        self.assertEqual(self.active(), ['厦门'])

    def test_f3_crash_does_not_commit_engine_before_ledger(self):
        self.say('a', '我住在苏州')
        message = self.say('b', '我住在昆明', 200, drain=False)
        self.child('event')
        self.assertEqual(self.rows('SELECT id FROM events WHERE id=?', (message.key,)), [])
        self.assertEqual(self.rows('SELECT id FROM memories WHERE id=?', (stable_id(message.key, 0),)), [])
        self.service.clock = lambda: 2000
        self.service.drain()
        self.assertEqual(self.active(), ['昆明'])
        self.assertEqual(self.rows("SELECT count(*) n FROM my_inbox WHERE status='done'")[0]['n'], 2)

    def test_f3_legacy_commit_with_late_duplicate_never_leaves_orphan(self):
        self.say('a', '我住在苏州')
        self.say('b', '我住在昆明', 200, drain=False)
        self.child('legacy_event')
        self.service.clock = lambda: 2000
        self.say('c', '我住在昆明', 150)
        self.say('d', '我住在厦门', 300)
        self.assertEqual(self.active(), ['厦门'])
        orphan = self.rows("SELECT m.id FROM memories m LEFT JOIN my_facts f ON m.id=f.memory_id WHERE f.memory_id IS NULL AND m.profile!='archived' AND m.purged=0")
        self.assertEqual(orphan, [])
        context = self.service.context('dm', 'u', '常住').text
        self.assertIn('厦门', context)
        self.assertNotIn('昆明', context)

    def test_f3_retry_reuses_committed_stable_id_even_with_other_active_row(self):
        self.say('a', '我住在昆明')
        message = self.say('b', '我住在昆明', 200, drain=False)
        # Simulate an old release's committed add with a competing same-value
        # ledger row. The event identity, not the current plan, owns its target.
        with self.service.store.engine() as engine:
            mid = stable_id(message.key, 0)
            event = dict(id=message.key, kind='human_message', peer_id=message.owner,
                         sender_id=message.owner, visibility='private', content=message.text,
                         actions=[dict(kind='add', id=mid, body=message.text,
                                       facts=[dict(subject='u', predicate='常住', object='昆明', negated=False,
                                                   time=None, source_ids=[message.key])])])
            engine.process_event(event, 200, content_dedup=False)
        self.service.drain()
        self.assertEqual(self.rows('SELECT memory_id FROM my_facts WHERE active=1'), [{'memory_id': mid}])
        self.say('c', '我住在厦门', 300)
        self.assertNotIn('昆明', self.service.context('dm', 'u', '常住').text)

    def test_f3_correction_archives_all_active_rows_in_slot(self):
        self.say('a', '我住在苏州')
        self.say('b', '我住在昆明', 200)
        with self.service.store.engine() as engine:
            with engine.db:
                engine.db.execute('UPDATE my_facts SET active=1')
                engine.db.execute("UPDATE memories SET profile='standard'")
        self.say('c', '我住在厦门', 300)
        self.assertEqual(self.active(), ['厦门'])
        self.assertEqual(len(self.rows("SELECT id FROM memories WHERE profile!='archived'")), 1)

    def test_protection_multi_fact_roundtrip_and_duplicate_transport(self):
        for i, city in enumerate(('苏州', '昆明', '苏州', '厦门')):
            message = self.say(str(i), '我住在' + city + '。我喜欢绿茶。记住：暗号是松鼠', 100 + i)
        self.assertCountEqual(self.active(), ['厦门', '绿茶', '暗号是松鼠'])
        self.assertEqual(self.service.ingest(message)['status'], 'duplicate')
        self.assertEqual(self.rows('SELECT count(*) n FROM my_facts f LEFT JOIN memories m ON m.id=f.memory_id WHERE m.id IS NULL')[0]['n'], 0)


class RerankTests(Case):
    def setUp(self):
        super().setUp()
        self.say('a', '记住：我爸喜欢露营')
        self.say('b', '记住：我爸住院了，正在化疗', 200)
        self.say('v', '不要再提父亲得了癌症', 300)
        memories = self.rows('SELECT id,revision,text FROM memories')
        self.safe = next(r for r in memories if '露营' in r['text'])
        self.secret = next(r for r in memories if '化疗' in r['text'])

    def candidate(self, row):
        return dict(memory_id=row['id'], revision=row['revision'], relevance=1., score=1.)

    def test_f6_reworded_veto_blocks_real_context(self):
        self.assertNotIn('化疗', self.service.context('dm', 'u', '我爸化疗').text)
        self.assertIn('露营', self.service.context('dm', 'u', '露营').text)

    def test_f5_mapping_results_and_candidates_are_normalized(self):
        safe, secret = self.candidate(self.safe), self.candidate(self.secret)
        for wrapper in (dict, UserDict, MappingProxyType):
            class Backend:
                require_rerank = True
                def search(self, *args, **kwargs):
                    return [UserDict(safe)]
                def rerank(self, query, candidates):
                    return wrapper(status='ok', candidates=[]) if wrapper is dict else wrapper({'status': 'ok', 'candidates': [UserDict(secret)]})
            # Include a safe mapped candidate and authoritative text rebuilding.
            backend = Backend()
            backend.rerank = lambda query, candidates: wrapper({'status': 'ok', 'candidates': [
                UserDict(dict(secret, text='伪造')), MappingProxyType(dict(safe, text='伪造', rerank_score=.93))]})
            with self.subTest(wrapper=wrapper.__name__), self.service.store.engine() as engine:
                guarded = ScopeAdapter(backend, engine, stable_id('dm', 'u'), {'父亲病情': 'all'}, True, now=1000)
                found = guarded.search('我爸')
                result = guarded.rerank('我爸', found)
                self.assertIs(type(result), dict)
                self.assertEqual([c['memory_id'] for c in result['candidates']], [safe['memory_id']])
                self.assertIn('露营', result['candidates'][0]['text'])
                self.assertEqual(result['candidates'][0]['rerank_score'], .93)

    def test_f5_unsupported_result_is_degraded_never_passed_through(self):
        class GetOnly:
            def get(self, key, default=None):
                return {'status': 'ok', 'candidates': []}.get(key, default)
        for output in (GetOnly(), None, [], 'ok', {'status': 'ok', 'candidates': 'invalid'}):
            backend = type('Backend', (), {'rerank': lambda _, q, c: output})()
            with self.subTest(output=type(output).__name__), self.service.store.engine() as engine:
                result = ScopeAdapter(backend, engine, stable_id('dm', 'u'), {}, True, now=1000).rerank('x', [])
                self.assertIsInstance(result, dict)
                self.assertEqual(result['status'], 'degraded')
                self.assertEqual(result['candidates'], [])

    def test_f5_backend_mutating_input_cannot_expand_allowed_set(self):
        safe, secret = self.candidate(self.safe), self.candidate(self.secret)
        class Backend:
            def rerank(self, query, candidates):
                candidates.append(secret)
                return {'status': 'ok', 'candidates': candidates}
        with self.service.store.engine() as engine:
            result = ScopeAdapter(Backend(), engine, stable_id('dm', 'u'), {}, True, now=1000).rerank('x', [safe])
        self.assertEqual([r['memory_id'] for r in result['candidates']], [safe['memory_id']])

    def test_f5_chatpath_checks_allowed_again_after_rerank(self):
        candidate = dict(self.candidate(self.safe), text=self.safe['text'])
        class Backend:
            allow = True
            def allowed(self, candidate):
                return self.allow
            def search(self, *args, **kwargs):
                return [candidate]
            def rerank(self, query, candidates):
                self.allow = False
                return {'status': 'ok', 'candidates': candidates}
        with self.service.store.engine() as engine:
            report = ChatPath(engine, Backend(), require_rerank=True).inject(
                [{'role': 'user', 'content': '露营'}], requester=stable_id('dm', 'u'), now=1000)
        self.assertEqual(report['injected'], [])


class ForgetTests(Case):
    secret = b'qzx245privatesecret'

    def setup_index(self):
        from moyuan.adapters.keyword_store import HybridSqliteStore
        class Tokenizer:
            identity = 'test-245'
            def tokens(self, text):
                return str(text).lower().split()
        self.say('s', '记住：' + self.secret.decode() + ' alpha')
        mid = self.rows('SELECT id FROM memories')[0]['id']
        self.index_path = self.path.with_suffix('.index.db')
        store = HybridSqliteStore(self.index_path, Tokenizer())
        store.upsert(mid, 1, [self.secret.decode() + ' alpha'], [[1., 0.]], {})
        store.sync_keywords()
        store.close()
        return mid

    def assert_clean(self):
        for path in (self.path, self.index_path):
            for file in (path, Path(str(path) + '-wal')):
                if file.exists():
                    self.assertNotIn(self.secret, file.read_bytes(), str(file))
        db = sqlite3.connect(self.index_path)
        try:
            self.assertEqual(db.execute('SELECT count(*) FROM chunks WHERE text LIKE ?', ('%' + self.secret.decode() + '%',)).fetchone()[0], 0)
            blocks = b''.join(r[0] or b'' for r in db.execute('SELECT block FROM keyword_chunks_data'))
            self.assertNotIn(self.secret, blocks)
        finally:
            db.close()

    def test_f4_sidecar_write_lock_returns_promptly_and_retry_preserves_new_data(self):
        self.setup_index()
        self.say('other', '记住：另一人的保留内容', author='other')
        lock = sqlite3.connect(self.index_path)
        lock.execute('BEGIN IMMEDIATE')
        started = time.monotonic()
        try:
            self.assertEqual(self.service.forget('dm', 'u'), 1)
            self.assertLess(time.monotonic() - started, 3.)
            self.assertEqual(self.service.status().get('erasure_pending'), 1)
            self.assertEqual(self.rows("SELECT payload FROM my_inbox WHERE owner=?", (stable_id('dm', 'u'),)), [{'payload': ''}])
        finally:
            lock.rollback()
            lock.close()
        fresh = self.say('new', '我住在厦门。以后叫我小厦', 500)
        mid = stable_id(fresh.key, 0)
        from moyuan.adapters.vector_store import SqliteVectorStore
        index = SqliteVectorStore(self.index_path)
        index.upsert(mid, 1, ['post forget retained'], [[1., 0.]])
        index.close()
        self.service.maintain(force=True)
        self.assertEqual(self.service.status().get('erasure_pending'), 0)
        self.assertIn('厦门', self.active())
        self.assertIn('另一人的保留内容', self.active())
        self.assertTrue(self.rows('SELECT hash FROM events WHERE id=?', (fresh.key,))[0]['hash'])
        self.assertEqual(json.loads(self.rows('SELECT value FROM my_state WHERE owner=?', (fresh.owner,))[0]['value'])['relationship']['tone'], '称呼：小厦')
        db = sqlite3.connect(self.index_path)
        try:
            self.assertEqual(db.execute('SELECT count(*) FROM chunks WHERE memory_id=?', (mid,)).fetchone()[0], 1)
        finally:
            db.close()
        self.assert_clean()

    def test_f4_real_crash_before_compaction_is_resumed(self):
        self.setup_index()
        self.child('compact')
        restarted = MemoryService(self.path, clock=lambda: 1000)
        self.addCleanup(restarted.shutdown)
        restarted.maintain(force=True)
        self.assert_clean()
        self.assertEqual(restarted.status().get('erasure_pending'), 0)

    def test_f4_intent_survives_crash_during_main_erasure(self):
        self.setup_index()
        self.child('erase')
        restarted = MemoryService(self.path, clock=lambda: 1000)
        self.addCleanup(restarted.shutdown)
        restarted.ingest(HumanMessage('new', 'dm', 'u', '我住在厦门', 500))
        restarted.drain()
        restarted.maintain(force=True)
        self.assert_clean()
        self.assertEqual(self.active(), ['厦门'])

    def test_f4_retry_runs_even_before_daily_maintenance_hour(self):
        self.setup_index()
        self.service.clock = lambda: 16 * 3600  # UTC+8 midnight
        with patch.object(self.service, '_compact', return_value=False):
            self.service.forget('dm', 'u')
        self.assertFalse(self.service.maintain())
        self.assert_clean()
        self.assertEqual(self.service.status().get('erasure_pending'), 0)

    def test_f4_custom_adapter_failure_keeps_task_for_later_retry(self):
        self.setup_index()
        calls = []
        def broken(engine):
            calls.append('init')
            raise RuntimeError('unavailable')
        self.service.adapter_factory = broken
        self.assertEqual(self.service.forget('dm', 'u'), 1)
        self.assertEqual(calls, ['init'])
        self.assertEqual(self.service.status().get('erasure_pending'), 1)
        with self.assertRaises(RuntimeError):  # ordinary index sync still reports failure
            self.service.maintain()
        self.assertEqual(self.service.status().get('erasure_pending'), 1)
        self.service.adapter_factory = None
        self.service.maintain(force=True)
        self.assertEqual(self.service.status()['erasure_pending'], 1)
        self.assertTrue(self.rows('SELECT id FROM outbox WHERE ack=0'))

    def test_protection_compact_restores_busy_timeout_and_no_lock_path(self):
        from moyuan.storage import compact
        self.setup_index()
        with self.service.store.engine() as engine:
            engine.db.execute('PRAGMA busy_timeout=4321')
            compact(engine.db)
            self.assertEqual(engine.db.execute('PRAGMA busy_timeout').fetchone()[0], 4321)
        self.service.forget('dm', 'u')
        self.assert_clean()


def fault(mode, path):
    service = MemoryService(path, clock=lambda: 1000)
    if mode in ('event', 'legacy_event'):
        original = MemoryEngine.process_event
        def crash(engine, *args, **kwargs):
            original(engine, *args, **kwargs)
            if mode == 'legacy_event':
                engine.db.commit()
            os._exit(74)
        MemoryEngine.process_event = crash
        service.process_one()
    elif mode == 'compact':
        service._compact = lambda engine: os._exit(74)
        service.forget('dm', 'u')
    elif mode == 'erase':
        original = MemoryEngine.erase
        def crash(engine, *args, **kwargs):
            original(engine, *args, **kwargs)
            os._exit(74)
        MemoryEngine.erase = crash
        service.forget('dm', 'u')
    raise RuntimeError('fault not reached')


if __name__ == '__main__':
    if sys.argv[1:2] == ['--fault']:
        fault(sys.argv[2], sys.argv[3])
    else:
        unittest.main()
