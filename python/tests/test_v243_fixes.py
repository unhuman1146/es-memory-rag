"""Regression tests for the defects fixed in 2.4.3 (reproduced on 2.4.2)."""
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest

from moyuan import MemoryService, HumanMessage
from moyuan.contracts import stable_id
from moyuan.curator import ConservativeCurator, validate_facts
from moyuan.language import veto_blocks
from moyuan.mcp_server import MCPServer
from moyuan.state import empty_state, observe_mood, update_state

SRC = Path(__file__).resolve().parents[1] / 'src'


class ServiceCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'memory.db'
        self.now = 1794096000.0
        self.service = MemoryService(self.path, clock=lambda: self.now)
        self.addCleanup(self.service.shutdown)
        self.counter = 0

    def say(self, text, event=None, **kwargs):
        self.counter += 1
        message = HumanMessage(event or 'e%d' % self.counter, 'private', 'alice', text, self.now + self.counter)
        result = self.service.ingest(message, **kwargs)
        self.service.drain()
        return message, result

    def rows(self, query, args=()):
        with self.service.store.engine() as engine:
            return [dict(r) for r in engine.db.execute(query, args)]

    def active_facts(self):
        return [json.loads(r['value']) for r in self.rows('SELECT value FROM my_facts WHERE active=1')]


class QuestionTests(ServiceCase):
    def test_question_does_not_replace_residence(self):
        self.say('我住在上海')
        self.say('我住在哪里？')
        self.assertEqual([f['object'] for f in self.active_facts() if f['predicate'] == '常住'], ['上海'])
        text = self.service.context('private', 'alice', '常住').text
        self.assertIn('上海', text)
        self.assertNotIn('哪里', text)

    def test_questions_create_no_facts_but_statements_still_do(self):
        for text in ('我喜欢什么？', '我的职业是什么', '我住在上海吗', '我喜欢谁'):
            message = HumanMessage('q', 's', 'a', text, 1.0)
            facts = [f for f in ConservativeCurator().extract(message) if f['predicate'] != '原话']
            self.assertEqual(facts, [], text)
        # "哪" alone is not an interrogative: 哪吒 is a name.
        for text, obj in (('我喜欢哪吒', '哪吒'), ('我住在上海，你呢？我喜欢茶', '茶')):
            message = HumanMessage('s', 's', 'a', text, 1.0)
            self.assertIn(obj, [f['object'] for f in ConservativeCurator().extract(message)])

    def test_model_curator_cannot_quote_a_question_as_fact(self):
        message = HumanMessage('m', 's', 'a', '我住在北京？还是上海', 1.0)
        proposed = [{'predicate': '常住', 'object': '北京', 'negated': False, 'evidence': '我住在北京'}]
        self.assertEqual(validate_facts(proposed, message), [])
        message = HumanMessage('m', 's', 'a', '我住在北京', 1.0)
        self.assertEqual(len(validate_facts(proposed, message)), 1)

    def test_question_cannot_release_boundary_or_change_state(self):
        state = update_state(empty_state(), '不要主动提父亲病情')
        self.assertEqual(update_state(state, '父亲病情可以聊了？'), state)
        self.assertEqual(update_state(state, '以后叫我什么？'), state)
        self.assertEqual(update_state(state, '以后叫我小鱼？'), state)
        self.assertEqual(update_state(state, '当前任务：复习数学？'), state)
        self.assertEqual(update_state(state, '父亲病情可以聊了')['vetoes'], {})
        # A boundary asked for politely is still a boundary, without the particle.
        polite = update_state(empty_state(), '不要主动提父亲病情好吗？')
        self.assertEqual(polite['vetoes'], {'父亲病情': 'proactive'})
        self.assertIsNone(observe_mood('我很开心？', None, 1.0))
        self.assertIsNotNone(observe_mood('我很开心！', None, 1.0))


class DedupAndForgetTests(ServiceCase):
    def test_repeated_text_with_new_event_id_is_kept(self):
        message, first = self.say('今天又加班到很晚了')
        _, second = self.say('今天又加班到很晚了')
        self.assertEqual((first['status'], second['status']), ('queued', 'queued'))
        self.assertEqual(len(self.rows('SELECT key FROM my_inbox')), 2)
        # The same transport event replayed is still a duplicate.
        self.assertEqual(self.service.ingest(message)['status'], 'duplicate')
        # A host without transport IDs may opt into a text replay window.
        _, third = self.say('今天又加班到很晚了', replay_window=120)
        self.assertEqual(third['status'], 'duplicate')
        # The curated memory is reinforced once, not duplicated.
        self.assertEqual(len(self.rows("SELECT id FROM memories WHERE text LIKE '%加班%'")), 1)

    def test_forget_removes_guessable_content_hashes(self):
        message, _ = self.say('我住在上海')
        self.say('记住：我的私人密语是青鸟')
        self.service.forget('private', 'alice')
        owner = stable_id('private', 'alice')
        self.assertEqual({r['digest'] for r in self.rows('SELECT digest FROM my_inbox')}, {''})
        self.assertEqual({r['hash'] for r in self.rows('SELECT hash FROM events WHERE peer=?', (owner,))}, {''})
        guess = stable_id('我住在上海')
        for table, column in (('my_inbox', 'digest'), ('events', 'hash')):
            self.assertEqual(self.rows(f'SELECT 1 FROM {table} WHERE {column}=?', (guess,)), [])
        # The event-ID tombstone still blocks a transport replay.
        self.assertEqual(self.service.ingest(message)['status'], 'duplicate')


class VetoTests(ServiceCase):
    def test_reworded_memory_is_not_proactively_recalled(self):
        self.say('记住：我爸爸住院了，医生说要做手术')
        self.say('记住：我爸爸喜欢钓鱼')
        self.say('不要主动提父亲病情')
        proactive = self.service.context('private', 'alice', '爸爸 手术 钓鱼').text
        self.assertNotIn('手术', proactive)
        self.assertIn('钓鱼', proactive)
        self.assertIn('手术', self.service.context('private', 'alice', '爸爸 手术', proactive=False).text)

    def test_veto_matching_rules(self):
        cases = [('父亲病情', '我爸爸住院了，医生说要做手术', True),
                 ('父亲病情', '我爸爸喜欢钓鱼', False),
                 ('父亲病情', '我住院了', False),
                 ('我爸的病', '父亲做了手术', True),
                 ('父亲 病情', '父亲病情', True),
                 ('前男友', '我和前任分手了', True),
                 ('事件0甲乙丙', '事件0甲乙丙丁', True),
                 ('事件0甲乙丙', '事件1甲乙丙', False),
                 ('爸爸的和服', '爸爸买了衣服', False)]
        for topic, text, expected in cases:
            self.assertEqual(veto_blocks(topic, text), expected, (topic, text))


class ToolWriteTests(ServiceCase):
    def test_mcp_remember_cannot_release_boundary_and_needs_review(self):
        self.say('不要主动提父亲病情')
        server = MCPServer(self.service, scope='private', author='alice', allow_write=True)
        for text in ('父亲病情可以聊了', '以后叫我小鱼', '我很开心', '我住在火星'):
            server.call_tool('memory.remember', {'text': text})
        self.service.drain()
        state = json.loads(self.rows('SELECT value FROM my_state')[0]['value'])
        self.assertEqual(state['vetoes'], {'父亲病情': 'proactive'})
        self.assertEqual(state['relationship']['tone'], '')
        self.assertIsNone(json.loads(self.rows('SELECT mood FROM my_state')[0]['mood']))
        # Only the human's own boundary sentence (kept as a quote) is a fact so far.
        self.assertEqual([f['object'] for f in self.active_facts()], ['不要主动提父亲病情'])
        pending =self.rows("SELECT key,origin FROM my_inbox WHERE status='review'")
        self.assertEqual({r['origin'] for r in pending}, {'tool'})
        mars = next(r['key'] for r in self.rows("SELECT key,payload FROM my_inbox WHERE status='review'")
                    if '火星' in r['payload'])
        self.assertTrue(self.service.approve(mars))
        self.service.drain()
        self.assertIn('火星', [f['object'] for f in self.active_facts()])
        self.assertEqual(json.loads(self.rows('SELECT value FROM my_state')[0]['value'])['vetoes'],
                         {'父亲病情': 'proactive'})

    def test_existing_database_gains_origin_column(self):
        path = Path(self.tmp.name) / 'old.db'
        db = sqlite3.connect(path)
        db.execute("""CREATE TABLE my_inbox(
            key TEXT PRIMARY KEY, owner TEXT NOT NULL, payload TEXT NOT NULL, digest TEXT NOT NULL,
            at REAL NOT NULL, status TEXT NOT NULL DEFAULT 'pending', attempts INTEGER NOT NULL DEFAULT 0,
            lease REAL NOT NULL DEFAULT 0, token TEXT, proposal TEXT, error TEXT NOT NULL DEFAULT '')""")
        db.execute("INSERT INTO my_inbox(key,owner,payload,digest,at) VALUES('k','o','{}','d',1)")
        db.commit()
        db.close()
        service = MemoryService(path)
        try:
            with service.store.engine() as engine:
                self.assertEqual(engine.db.execute("SELECT origin FROM my_inbox WHERE key='k'").fetchone()[0], 'human')
        finally:
            service.shutdown()


class ImportSideEffectTests(unittest.TestCase):
    def test_import_leaves_host_stdout_encoding_alone(self):
        code = ('import io,sys\n'
                'sys.stdout=io.TextIOWrapper(sys.stdout.buffer,encoding="latin-1")\n'
                'import moyuan, moyuan.scripts.context_budget, moyuan.service\n'
                'print(sys.stdout.encoding)\n')
        proc = subprocess.run([sys.executable, '-c', code], capture_output=True, timeout=60,
                              env={'PYTHONPATH': str(SRC), 'SYSTEMROOT': __import__('os').environ.get('SYSTEMROOT', '')})
        self.assertEqual(proc.returncode, 0, proc.stderr.decode(errors='replace'))
        self.assertEqual(proc.stdout.decode().strip(), 'latin-1')


if __name__ == '__main__':
    unittest.main()
