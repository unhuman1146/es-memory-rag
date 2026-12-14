"""Against a real local Hermes checkout; no fake provider base or fake manager."""
import ast
from contextlib import suppress
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SDK = os.environ.get('HERMES_SDK', '')
if SDK:
    sys.path.insert(0, SDK)
    from agent.memory_provider import MemoryProvider, is_trivial_prompt
    from agent.memory_manager import MemoryManager
    from hermes_constants import set_hermes_home_override, reset_hermes_home_override
    from plugins.memory import load_memory_provider
    from moyuan.integrations.hermes import MoyuanMemoryProvider, prefetch_for_turn
from moyuan.install import apply_install


@unittest.skipUnless(SDK, 'set HERMES_SDK to the actual compatible Hermes checkout')
class HermesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home, self.sdk = Path(self.tmp.name) / 'profile', Path(self.tmp.name) / 'sdk'
        self.home.mkdir()
        (self.sdk / 'agent').mkdir(parents=True)
        shutil.copy2(Path(SDK) / 'agent/turn_context.py', self.sdk / 'agent/turn_context.py')
        (self.home / 'config.yaml').write_text('memory:\n  provider: builtin\n', encoding='utf-8')
        (self.home / 'moyuan.json').write_text('{"worker":false}', encoding='utf-8')
        self.install = apply_install(self.home, self.sdk)
        self.home_token = set_hermes_home_override(self.home)
        self.addCleanup(reset_hermes_home_override, self.home_token)
        self.provider = load_memory_provider('moyuan', register_skills=False)
        self.assertIsInstance(self.provider, MemoryProvider)
        self.manager = MemoryManager()
        self.manager.add_provider(self.provider)
        self.manager.initialize_all('session-1', hermes_home=str(self.home), platform='qq',
                                    user_id='alice', chat_type='group', gateway_session_key='qq:group:42')
        self.addCleanup(self.manager.shutdown_all)

    def start(self, text, author='alice'):
        self.manager.on_turn_start(1, text, author_id=author, author_is_bot=False)

    def test_real_loader_manager_intake_prefetch_and_tool_dispatch(self):
        self.start('我喜欢茶')
        self.provider.service.drain()
        result = self.manager.prefetch_all('喜欢茶', session_id='session-1')
        self.assertIn('茶', result)
        self.assertIn('常驻状态', result)
        result = self.manager.handle_tool_call('moyuan_recall', {'query': '喜欢茶'}, session_id='session-1')
        self.assertIn('喜欢', result)

    def test_group_author_is_per_turn_and_missing_author_fails_closed(self):
        self.start('记住：私人暗号青鸟', 'alice')
        self.provider.service.drain()
        self.start('记得青鸟吗', 'bob')
        self.assertNotIn('青鸟', self.manager.prefetch_all('青鸟', session_id='session-1'))
        self.start('记得青鸟吗', None)
        self.assertIn('缺少可信', self.manager.prefetch_all('青鸟', session_id='session-1'))

    def test_state_survives_session_switch_through_stable_gateway_scope(self):
        self.start('以后叫我小鱼。不要主动提父亲病情')
        self.provider.on_session_switch('session-2', reset=True)
        self.start('好的')
        result = self.manager.prefetch_all('好的', session_id='session-2')
        self.assertIn('小鱼', result)
        self.assertIn('父亲病情', result)

    def test_unanswered_input_saved_and_bot_not_human(self):
        self.start('我喜欢咖啡')
        self.provider.service.drain()
        self.assertEqual(self.provider.service.status()['queue'], {'done': 1})
        self.manager.on_turn_start(2, '我喜欢毒蘑菇', author_id='alice', author_is_bot=True)
        self.provider.service.drain()
        self.assertEqual(self.provider.service.status()['queue'], {'done': 1})

    def test_sync_generation_does_not_claim_transport_delivery(self):
        self.start('我喜欢茶')
        self.provider.service.drain()
        self.manager.prefetch_all('喜欢茶', session_id='session-1')
        with self.provider.service.store.engine() as engine:
            before = engine.db.execute('SELECT weight FROM memories').fetchone()[0]
        self.provider.sync_turn('我喜欢茶', '我记得你喜欢茶', session_id='session-1', turn_author={'id': 'alice'})
        with self.provider.service.store.engine() as engine:
            self.assertEqual(engine.db.execute('SELECT weight FROM memories').fetchone()[0], before)
            self.assertEqual(engine.db.execute('SELECT count(*) FROM my_turns').fetchone()[0], 1)

    def test_real_patched_turn_function_injects_even_trivial_prompt(self):
        # Execute the exact function in the patched source, with the real manager.
        tree = ast.parse((self.sdk / 'agent/turn_context.py').read_text(encoding='utf-8'))
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_memory_turn_start_and_prefetch')
        namespace = {'Any': object, 'Optional': __import__('typing').Optional, 'suppress': suppress,
                     '_memory_query_text': lambda x: x, 'is_trivial_prompt': is_trivial_prompt}
        exec(compile(ast.Module(body=[node], type_ignores=[]), '<actual Hermes patched function>', 'exec'), namespace)
        agent = SimpleNamespace(_memory_manager=self.manager, _user_turn_count=1, session_id='session-1', _emit_status=lambda text: None)
        fn = namespace['_memory_turn_start_and_prefetch']
        fn(agent, '不要主动提父亲病情', {'id': 'alice'})
        result = fn(agent, 'ok', {'id': 'alice'})
        self.assertIn('父亲病情', result)
        with patch.object(self.manager, 'prefetch_all', return_value=''):
            with self.assertRaises(RuntimeError):
                fn(agent, 'ok', {'id': 'alice'})

    def test_profile_instances_are_new_and_never_rebound(self):
        other = load_memory_provider('moyuan', register_skills=False)
        self.assertIsNot(other, self.provider)
        with self.assertRaises(RuntimeError):
            self.provider.initialize('other', hermes_home=str(self.home))

    def test_selected_provider_initialization_failure_cannot_silently_drop_state(self):
        empty_manager = MemoryManager()
        with self.assertRaises(RuntimeError):
            prefetch_for_turn(empty_manager, 'ok', 'session-1', True)

    def test_tool_cannot_write_state_or_spoof_author(self):
        self.start('我喜欢茶')
        with self.assertRaises(ValueError):
            self.provider.handle_tool_call('moyuan_recall', {'query': '茶', 'author': 'bob'})
        with self.assertRaises(PermissionError):
            self.provider.handle_tool_call('moyuan_recall', {'query': '茶'}, hermes_home=str(self.home.parent / 'other'))

    def test_subagent_does_not_ingest_human_or_assistant_facts(self):
        other = MoyuanMemoryProvider()
        other.initialize('sub', hermes_home=str(self.home), platform='subagent', agent_context='subagent')
        other.on_turn_start(1, '我喜欢茶', author_id='sub')
        other.sync_turn('我喜欢茶', 'answer')
        self.assertEqual(other.service.status()['queue'], {})
        other.shutdown()
