"""2.4.6 regressions; run unchanged against either source via PYTHONPATH."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from moyuan import HumanMessage, MemoryService
from moyuan.curator import ConservativeCurator, validate_facts
from moyuan.language import asks, is_question, split_clauses
from moyuan.state import empty_state, observe_mood, update_state


QUOTES = (('“', '”'), ('「', '」'), ('『', '』'), ('‘', '’'),
          ('"', '"'), ("'", "'"), ('`', '`'), ('``', '``'))
COMMANDS = (('不要主动提', 'proactive'), ('别主动提', 'proactive'),
            ('请不要主动提起', 'proactive'), ('请别主动提起', 'proactive'),
            ('不要再提', 'all'), ('以后不要再提', 'all'))


def seeded():
    state = empty_state()
    state['vetoes'] = {'父亲病情': 'proactive', '母亲病情': 'all'}
    state['relationship'] = {'distance': '生疏', 'tone': '称呼：小鱼', 'open_tension': '我对你很生气'}
    state['open_loops'] = {'复查': 'waiting'}
    state['task'] = '复习'
    return state


class QuotedVetoTests(unittest.TestCase):
    def test_set_all_quote_styles_and_verbs(self):
        for left, right in QUOTES:
            for verb, scope in COMMANDS:
                text = verb + left + '父亲病情' + right
                with self.subTest(text=text):
                    self.assertEqual(update_state(empty_state(), text)['vetoes'], {'父亲病情': scope})

    def test_set_polite_questions(self):
        for left, right in QUOTES:
            for tail in ('好吗？', '行吗?', '可以吗？', '好不好？', '行不行？', '吧', '吗？', '呢', '嘛', '\n好吗？'):
                text = '不要主动提' + left + '父亲病情' + right + tail
                with self.subTest(text=text):
                    self.assertEqual(update_state(empty_state(), text)['vetoes'], {'父亲病情': 'proactive'})

    def test_multiple_clauses_and_multiline(self):
        for sep in ('。', '！', '\n', '\r\n'):
            text = sep.join(('不要主动提“父亲病情”', '以后不要再提「母亲病情」', '当前任务：复查'))
            with self.subTest(sep=sep):
                state = update_state(empty_state(), text)
                self.assertEqual(state['vetoes'], {'父亲病情': 'proactive', '母亲病情': 'all'})
                self.assertEqual(state['task'], '复查')

    def test_multiline_before_topic_and_outer_whitespace(self):
        for text in ('不要主动提\n“父亲病情”', '不要再提\r\n「父亲病情」',
                     '请不要主动提起  “  父亲病情  ” 好吗？'):
            with self.subTest(text=text):
                scope = 'all' if '不要再提' in text else 'proactive'
                self.assertEqual(update_state(empty_state(), text)['vetoes'], {'父亲病情': scope})

    def test_release_all_quote_styles_and_scopes(self):
        for left, right in QUOTES:
            for scope in ('proactive', 'all'):
                for suffix in ('可以聊了', '现在可以聊了'):
                    state = seeded()
                    state['vetoes']['父亲病情'] = scope
                    text = left + '父亲病情' + right + suffix
                    with self.subTest(text=text, scope=scope):
                        self.assertEqual(update_state(state, text)['vetoes'], {'母亲病情': 'all'})

    def test_set_and_release_same_normalized_topic(self):
        for left, right in QUOTES:
            for topic in ('父亲病情', ' 项目 A ', '项目吗', '项目现在', '甲。乙？', '我们是朋友。我很开心'):
                quoted = left + topic + right
                with self.subTest(quoted=quoted):
                    state = update_state(empty_state(), '不要再提' + quoted + '好吗？')
                    self.assertEqual(state['vetoes'], {topic.strip(): 'all'})
                    self.assertEqual(update_state(state, quoted + '可以聊了')['vetoes'], {})

    def test_cross_style_and_bare_topic_release(self):
        state = update_state(empty_state(), '不要主动提“父亲病情”')
        self.assertEqual(state['vetoes'], {'父亲病情': 'proactive'})
        for text in ('「父亲病情」可以聊了', '父亲病情可以聊了', '“ 父亲病情 ” 现在可以聊了'):
            with self.subTest(text=text):
                self.assertEqual(update_state(state, text)['vetoes'], {})

    def test_message_order_is_preserved(self):
        for first, second, expected in (
                ('不要主动提“父亲病情”', '父亲病情可以聊了', {}),
                ('父亲病情可以聊了', '不要主动提“父亲病情”', {'父亲病情': 'proactive'}),
                ('“父亲病情”可以聊了', '不要再提父亲病情', {'父亲病情': 'all'}),
                ('不要再提父亲病情', '“父亲病情”可以聊了', {}),
                ('不要主动提“父亲病情”', '不要再提「父亲病情」', {'父亲病情': 'all'})):
            with self.subTest(first=first, second=second):
                self.assertEqual(update_state(seeded(), first + '。' + second)['vetoes'],
                                 dict({'母亲病情': 'all'}, **expected))

    def test_topic_length_limit_ignores_delimiters(self):
        for length in (1, 100):
            topic = '甲' * length
            state = update_state(empty_state(), '不要再提“' + topic + '”')
            self.assertEqual(state['vetoes'], {topic: 'all'})
            self.assertEqual(update_state(state, '“' + topic + '”可以聊了')['vetoes'], {})
        self.assertEqual(update_state(empty_state(), '不要再提“' + '甲' * 101 + '”'), empty_state())

    def test_quoted_or_reported_whole_commands_are_inert(self):
        for left, right in QUOTES:
            for command in ('不要主动提父亲病情', '不要再提父亲病情', '父亲病情可以聊了',
                            '不要主动提「父亲病情」', '「父亲病情」可以聊了'):
                for prefix in ('', '他说', '请分析：'):
                    text = prefix + left + command + right
                    with self.subTest(text=text):
                        self.assertEqual(update_state(seeded(), text), seeded())
                        self.assertEqual(update_state(empty_state(), text), empty_state())

    def test_blockquote_line_cannot_set_or_release(self):
        for prefix in ('> ', '  > ', '\t＞ ', '> `注释` ', '> “说明” '):
            text = prefix + '不要再提“父亲病情”。“母亲病情”可以聊了'
            with self.subTest(text=text):
                self.assertEqual(update_state(seeded(), text), seeded())
                self.assertEqual(update_state(empty_state(), text), empty_state())

    def test_fenced_and_unclosed_quoted_commands_are_inert(self):
        commands = '不要再提“父亲病情”。“母亲病情”可以聊了'
        for fence in ('```', '````', '~~~', '~~~~'):
            for tail in ('', '\n' + fence):
                text = fence + '\n' + commands + tail
                with self.subTest(text=text):
                    self.assertEqual(update_state(seeded(), text), seeded())
        for left, _ in QUOTES:
            text = '他说' + left + '说明\n' + commands
            with self.subTest(text=text):
                self.assertEqual(update_state(seeded(), text), seeded())

    def test_verb_cannot_be_wholly_or_partly_quoted(self):
        for text in ('“不要主动提”父亲病情', '不要“主动提”父亲病情', '“不要”主动提父亲病情',
                     '“父亲病情可以聊”了', '父亲病情“可以聊了”', '“父亲病情”“可以聊了”',
                     '“父亲病情可以聊了”可以聊了', '不要主动提“父亲病情”。“母亲病情可以聊了”'):
            with self.subTest(text=text):
                self.assertEqual(update_state(seeded(), text), seeded())

    def test_release_questions_and_confirmation_tails_are_inert(self):
        for left, right in QUOTES:
            for tail in ('？', '!?', '！\n？', '。\t\n？', '吗', '\n吗？', '\n对吧',
                         '，对不对', '\n还是不聊呢'):
                text = left + '父亲病情' + right + '可以聊了' + tail
                with self.subTest(text=text):
                    self.assertEqual(update_state(seeded(), text), seeded())

    def test_release_does_not_guess_similar_topic(self):
        for topic in ('父亲', '病情', '我爸住院', '父亲病情可以聊了', '母亲'):
            with self.subTest(topic=topic):
                self.assertEqual(update_state(seeded(), '“' + topic + '”可以聊了'), seeded())

    def test_incomplete_nested_or_multiple_topic_quotes_stay_inert(self):
        for raw in ('“父亲病情', '“父亲病情」', '“父亲「病情」”', '“父亲”“病情”',
                    '“父亲”病情', '父亲“病情”', '“”', '“  ”', '`父亲病情``',
                    '“父亲\n病情”', '```\n父亲病情\n```', '~~~父亲病情~~~'):
            for text in ('不要再提' + raw, raw + '可以聊了'):
                with self.subTest(text=text):
                    self.assertEqual(update_state(seeded(), text), seeded())

    def test_no_clause_splitting_inside_quoted_topic(self):
        topic = '母亲病情可以聊了。我们是朋友。我很开心。我住在火星'
        text = '不要再提“' + topic + '”'
        expected = seeded()
        expected['vetoes'][topic] = 'all'
        self.assertEqual(update_state(seeded(), text), expected)
        self.assertIsNone(observe_mood(text, None, 100))
        message = HumanMessage('x', 'dm', 'u', text, 100)
        self.assertEqual([f for f in ConservativeCurator().extract(message) if f['predicate'] != '原话'], [])

    def test_other_state_and_mood_remain_protected(self):
        commands = ('我们是朋友', '以后叫我小王', '我原谅你了', '我很开心',
                    '待跟进：预约', '已解决：复查', '当前任务：写作', '当前任务完成了')
        for left, right in QUOTES:
            for command in commands:
                for text in (left + command + right, command + left + '旁白' + right):
                    with self.subTest(text=text):
                        self.assertEqual(update_state(seeded(), text), seeded())
                        self.assertIsNone(observe_mood(text, None, 100))

    def test_facts_and_partial_model_evidence_stay_protected(self):
        for text in ('我住在昆明“鼓楼区”', '我住在昆明\n“转述”', '我喜欢“咖啡”',
                     '不要主动提“我住在昆明”', '“我住在昆明”可以聊了',
                     '> 不要主动提“父亲病情”。我住在昆明'):
            with self.subTest(text=text):
                message = HumanMessage('x', 'dm', 'u', text, 100)
                self.assertEqual([f for f in ConservativeCurator().extract(message) if f['predicate'] != '原话'], [])
                if '我住在昆明' in text:
                    proposal = dict(predicate='常住', object='昆明', evidence='我住在昆明', negated=False)
                    self.assertEqual(validate_facts([proposal], message), [])

    def test_direct_clauses_after_quotes_still_work(self):
        for prefix in ('他说“不要再提母亲病情”。', '> “父亲病情”可以聊了\n'):
            text = prefix + '不要主动提“父亲病情”。我们是朋友。我很开心。我住在昆明'
            with self.subTest(prefix=prefix):
                state = update_state(empty_state(), text)
                self.assertEqual(state['vetoes'], {'父亲病情': 'proactive'})
                self.assertEqual(state['relationship']['distance'], '熟悉')
                self.assertEqual(observe_mood(text, None, 100)['valence'], .7)
                self.assertEqual([f['object'] for f in ConservativeCurator().extract(
                    HumanMessage('x', 'dm', 'u', text, 100))], ['昆明'])

    def test_haishi_conservative_rule_is_unchanged(self):
        self.assertTrue(is_question('我还是住在昆明'))
        self.assertTrue(asks('我还是住在昆明'))
        state = empty_state()
        state['vetoes']['还是那个项目'] = 'all'
        for text in ('还是那个项目可以聊了', '“还是那个项目”可以聊了'):
            self.assertEqual(update_state(state, text), state)

    def test_default_splitter_still_drops_quoted_clauses(self):
        self.assertEqual(split_clauses('不要主动提“父亲病情”。我住在昆明'), [('我住在昆明', False)])

    def test_input_state_is_not_mutated(self):
        state = seeded()
        original = copy.deepcopy(state)
        result = update_state(state, '“父亲病情”可以聊了。不要再提“新主题”')
        self.assertEqual(state, original)
        self.assertEqual(result['vetoes'], {'母亲病情': 'all', '新主题': 'all'})


class QuotedVetoIntegrationTests(unittest.TestCase):
    def test_service_persists_boundary_and_release(self):
        with tempfile.TemporaryDirectory(prefix='moyuan-246-') as directory:
            service = MemoryService(Path(directory) / 'memory.db', clock=lambda: 1000)
            try:
                def say(event, text, origin='human'):
                    service.ingest(HumanMessage(event, 'dm', 'u', text, 100), origin=origin)
                    service.drain()

                def vetoes():
                    with service.store.engine() as engine:
                        return json.loads(engine.db.execute('SELECT value FROM my_state').fetchone()[0])['vetoes']

                say('set', '不要主动提“父亲病情”')
                self.assertEqual(vetoes(), {'父亲病情': 'proactive'})
                say('quoted-release', '他说“父亲病情可以聊了”')
                self.assertEqual(vetoes(), {'父亲病情': 'proactive'})
                say('tool-release', '“父亲病情”可以聊了', origin='tool')
                self.assertEqual(vetoes(), {'父亲病情': 'proactive'})
                say('release', '「父亲病情」可以聊了')
                self.assertEqual(vetoes(), {})
            finally:
                service.shutdown()


if __name__ == '__main__':
    unittest.main()
