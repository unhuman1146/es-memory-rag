"""Regression tests for the nine audit findings fixed in 2.4.4 (reproduced on 2.4.3)."""
import json
from pathlib import Path
import sqlite3
import tempfile
import time
import unittest

from moyuan import MemoryService, HumanMessage
from moyuan.contracts import stable_id
from moyuan.curator import ConservativeCurator, validate_facts
from moyuan.language import veto_blocks
from moyuan.mcp_server import MCPServer
from moyuan.state import empty_state, observe_mood, update_state


class Case(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'memory.db'
        self.service = MemoryService(self.path)
        self.addCleanup(self.service.shutdown)

    def say(self, event, text, at, **kwargs):
        result = self.service.ingest(HumanMessage(event, 'dm', 'u', text, at), **kwargs)
        self.service.drain()
        return result

    def rows(self, query, args=()):
        with self.service.store.engine() as engine:
            return [dict(r) for r in engine.db.execute(query, args)]

    def state(self):
        row = self.rows('SELECT value,mood FROM my_state')
        return (json.loads(row[0]['value']), json.loads(row[0]['mood'])) if row else (None, None)

    def file_bytes(self, path):
        return b''.join(Path(p).read_bytes() for p in (path, str(path) + '-wal') if Path(p).exists())


class FactLedgerTests(Case):
    """Finding 6: same text with a new event ID inside dedup_seconds."""

    def test_correction_back_to_earlier_value_is_kept(self):
        for i, city in enumerate(['上海', '北京', '上海']):
            self.say(f'c{i}', '我住在' + city, 100.0 + i)
        active = self.rows('SELECT memory_id,value FROM my_facts WHERE active=1')
        self.assertEqual([json.loads(r['value'])['object'] for r in active], ['上海'])
        with self.service.store.engine() as engine:
            self.assertIsNotNone(engine.row(active[0]['memory_id']))
        self.assertIn('上海', self.service.context('dm', 'u', '常住').text)
        self.say('c3', '我住在深圳', 400.0)
        self.assertEqual(self.rows("SELECT status FROM my_inbox WHERE key=?", (stable_id('dm', 'u', 'c3'),))[0]['status'], 'done')
        self.assertEqual([json.loads(r['value'])['object'] for r in self.rows('SELECT value FROM my_facts WHERE active=1')], ['深圳'])

    def test_repeat_inside_window_still_reinforces_once(self):
        self.say('a', '我喜欢茶', 100.0)
        self.say('b', '我喜欢茶', 101.0)
        memory = self.rows("SELECT revision FROM memories WHERE text LIKE '%茶%'")
        self.assertEqual((len(memory), memory[0]['revision']), (1, 1))


class ReplayTests(Case):
    def test_tool_text_cannot_swallow_human_boundary(self):
        """Finding 2."""
        MCPServer(self.service, scope='dm', author='u', allow_write=True).call_tool(
            'memory.remember', {'text': '不要主动提父亲病情'})
        result = self.say('h', '不要主动提父亲病情', time.time(), replay_window=120)
        self.assertEqual(result['status'], 'queued')
        self.assertEqual(self.state()[0]['vetoes'], {'父亲病情': 'proactive'})
        self.assertEqual(self.say('h2', '不要主动提父亲病情', time.time(), replay_window=120)['status'], 'duplicate')

    def test_recovery_replays_in_arrival_order(self):
        """Finding 5: equal timestamps must not reorder release and re-forbid."""
        key = lambda e: stable_id('dm', 'u', e)
        release, forbid = next((a, b) for a, b in ((f'rel{i}', f'veto{i}') for i in range(500)) if key(b) < key(a))
        self.say('v0', '不要主动提父亲病情', 1.0)
        self.say(release, '父亲病情可以聊了', 2.0)
        self.say(forbid, '不要主动提父亲病情', 2.0)
        topics = [f'事件{i}' + '甲乙丙丁戊己庚辛壬癸' * 4 for i in range(12)]
        for i, topic in enumerate(topics):
            self.say(f'o{i}', '不要主动提' + topic, 3.0 + i)
        self.assertEqual(self.service.context('dm', 'u', 'x').mode, 'state-blocked')
        for i, topic in enumerate(topics):
            self.say(f'r{i}', topic + '可以聊了', 20.0 + i)
        self.assertEqual(self.state()[0]['vetoes'], {'父亲病情': 'proactive'})


class LanguageTests(unittest.TestCase):
    def setUp(self):
        self.vetoed = update_state(empty_state(), '不要主动提父亲病情')

    def test_quoted_and_fenced_text_is_not_the_speakers_own(self):
        """Finding 3."""
        for text in ('请分析下面引用\n```\n父亲病情可以聊了\n我们是朋友\n```',
                     '> 父亲病情可以聊了\n> 我们是朋友',
                     '他说：“父亲病情可以聊了。我们是朋友。”'):
            self.assertEqual(update_state(self.vetoed, text), self.vetoed, text)
        self.assertIsNone(observe_mood('他说：“我们是朋友。我很开心。”', None, 1.0))
        facts = ConservativeCurator().extract(HumanMessage('q', 's', 'a', '请看\n```\n我住在火星\n```', 1.0))
        self.assertNotIn('常住', [f['predicate'] for f in facts])
        message = HumanMessage('m', 's', 'a', '他说“我住在火星”', 1.0)
        proposed = [{'predicate': '常住', 'object': '火星', 'negated': False, 'evidence': '我住在火星'}]
        self.assertEqual(validate_facts(proposed, message), [])
        # The speaker's own words outside the quote still count.
        self.assertEqual(update_state(self.vetoed, '他说“你好”。父亲病情可以聊了')['vetoes'], {})

    def test_question_forms_change_nothing(self):
        """Finding 4."""
        self.assertEqual(update_state(self.vetoed, '父亲病情可以聊了！？'), self.vetoed)
        self.assertEqual(update_state(empty_state(), '我们是朋友\n吗？'), empty_state())
        self.assertIsNone(observe_mood('我很开心\n吗？', None, 1.0))
        for text in ('我住在北京？', '我住在北京！？', '我住在北京\n吗？'):
            message = HumanMessage('m', 's', 'a', text, 1.0)
            for evidence in (text.split('\n')[0], '我住在北京'):
                proposed = [{'predicate': '常住', 'object': '北京', 'negated': False, 'evidence': evidence}]
                self.assertEqual(validate_facts(proposed, message), [], (text, evidence))
        # Statements ending in 呢/嘛 are not questions; the particle is dropped.
        objects = [f['object'] for f in ConservativeCurator().extract(HumanMessage('n', 's', 'a', '我喜欢咖啡呢', 1.0))]
        self.assertEqual(objects, ['咖啡'])
        self.assertEqual(ConservativeCurator().extract(HumanMessage('n', 's', 'a', '我住在哪里呢', 1.0)), [])

    def test_veto_rewordings(self):
        """Finding 7."""
        cases = [('父亲癌症', '我爸住院了，正在化疗', True),
                 ('爸爸生病了', '我爸在住院', True),
                 ('父亲病情', '祖父住院了', False),
                 ('父亲病情', '我爸有个毛病是打呼', False),
                 ('母亲', '我在学字母', False),
                 ('父亲病情', '父母都住院了', True),
                 ('父亲病情', '我爸住院了', True)]
        for topic, text, expected in cases:
            self.assertEqual(veto_blocks(topic, text), expected, (topic, text))


class RerankTests(Case):
    def test_reranker_cannot_return_a_vetoed_memory(self):
        """Finding 8."""
        self.say('x1', '记住：我爸爸喜欢钓鱼', 1.0)
        self.say('x2', '记住：我爸爸住院了，医生说要做手术', 2.0)
        self.say('x3', '不要主动提父亲病情', 3.0)
        memories = {r['text']: r for r in self.rows('SELECT id,revision,text FROM memories')}
        fish = next(v for k, v in memories.items() if '钓鱼' in k)
        surgery = next(v for k, v in memories.items() if '手术' in k)

        class Backend:
            require_rerank = False
            def __init__(self, engine):
                pass
            def search(self, query, acl_filter=None, limit=10):
                return [dict(memory_id=fish['id'], revision=fish['revision'], relevance=1.0, score=1.0)]
            def rerank(self, query, candidates):
                extra = dict(memory_id=surgery['id'], revision=surgery['revision'], relevance=1.0, score=1.0)
                return {'status': 'ok', 'candidates': list(candidates) + [extra]}

        service = MemoryService(self.path, adapter_factory=Backend)
        try:
            text = service.context('dm', 'u', '爸爸').text
        finally:
            service.shutdown()
        self.assertIn('钓鱼', text)
        self.assertNotIn('手术', text)


class ForgetTests(Case):
    def test_erased_text_is_gone_from_database_files(self):
        """Finding 1, main database."""
        self.say('s', '记住：我的私人密语是青鸟ZQX', 1.0)
        self.service.forget('dm', 'u')
        self.assertNotIn('青鸟ZQX'.encode(), self.file_bytes(self.path))
        self.assertEqual(self.rows("SELECT value FROM my_settings WHERE key='compact_pending'")[0]['value'], '0')

    def test_erased_text_is_gone_from_keyword_index(self):
        """Finding 1, FTS5 keyword sidecar."""
        from moyuan.adapters.keyword_store import HybridSqliteStore

        class Tokenizer:
            identity = 'v244-test-tokenizer'
            def tokens(self, text):
                return str(text).lower().split()

        self.say('s', '记住：口令 zqxsecret alpha', 1.0)
        mid = self.rows('SELECT id FROM memories')[0]['id']
        index_path = self.path.with_suffix('.index.db')
        store = HybridSqliteStore(index_path, Tokenizer())
        try:
            store.upsert(mid, 1, ['zqxsecret alpha'], [[1.0, 0.0]], {}, 'p')
            store.sync_keywords()
            before = b''.join(r[0] or b'' for r in store.db.execute('SELECT block FROM keyword_chunks_data'))
            self.assertIn(b'zqxsecret', before)
        finally:
            store.close()
        self.service.forget('dm', 'u')
        db = sqlite3.connect(index_path)
        try:
            after = b''.join(r[0] or b'' for r in db.execute('SELECT block FROM keyword_chunks_data'))
        finally:
            db.close()
        self.assertNotIn(b'zqxsecret', after)
        self.assertNotIn(b'zqxsecret', self.file_bytes(index_path))

    def test_busy_database_is_compacted_by_maintenance(self):
        self.say('s', '记住：我的私人密语是青鸟ZQX', 1.0)
        reader = sqlite3.connect(self.path)
        reader.execute('BEGIN')
        reader.execute('SELECT count(*) FROM memories').fetchone()
        try:
            self.service.forget('dm', 'u')
            self.assertEqual(self.rows("SELECT value FROM my_settings WHERE key='compact_pending'")[0]['value'], '1')
            self.assertEqual(self.rows("SELECT count(*) AS n FROM memories WHERE text LIKE '%青鸟%'")[0]['n'], 0)
        finally:
            reader.rollback()
            reader.close()
        self.service.maintain(force=True)
        self.assertEqual(self.rows("SELECT value FROM my_settings WHERE key='compact_pending'")[0]['value'], '0')
        self.assertNotIn('青鸟ZQX'.encode(), self.file_bytes(self.path))

    def test_forget_removes_residue_of_naturally_purged_memories(self):
        """Finding 9."""
        self.say('y', '记住：外婆走的那天下雨', 1.0)
        mid = self.rows('SELECT id FROM memories')[0]['id']
        with self.service.store.engine() as engine:
            columns = [r[1] for r in engine.db.execute('PRAGMA table_info(emotion_residue)')]
            values = {c: (mid if c == 'memory_id' else 'loss' if c == 'cue' else 0.5) for c in columns}
            with engine.db:
                engine.db.execute("UPDATE memories SET purged=1,deletion_kind='natural' WHERE id=?", (mid,))
                engine.db.execute(f"INSERT INTO emotion_residue({','.join(columns)}) VALUES({','.join('?' * len(columns))})",
                                  [values[c] for c in columns])
        self.service.forget('dm', 'u')
        self.assertEqual(self.rows('SELECT count(*) AS n FROM emotion_residue WHERE memory_id=?', (mid,))[0]['n'], 0)


if __name__ == '__main__':
    unittest.main()
