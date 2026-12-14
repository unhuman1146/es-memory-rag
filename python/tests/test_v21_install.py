import json
from pathlib import Path
import tempfile
import unittest
from moyuan.install import OLD, NEW, hook_kind, apply_install, rollback, install_plan

# Literal published 2.1 hook, taken from the supplied source archive. Do not
# derive this fixture from the installer's current recognition patterns.
PUBLISHED_21 = '''    # Moyuan 2.1 mandatory state hook (reversible compatibility patch).
    from moyuan.integrations.hermes import prefetch_for_turn
    ext_prefetch_cache = prefetch_for_turn(
        agent._memory_manager, _query, agent.session_id, is_trivial_prompt(_query)
    )
'''
PUBLISHED_22 = PUBLISHED_21.replace('Moyuan 2.1', 'Moyuan 2.2')


class InstallTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home, self.root = Path(self.tmp.name) / 'home', Path(self.tmp.name) / 'hermes'
        self.home.mkdir()
        (self.root / 'agent').mkdir(parents=True)
        (self.root / 'agent/turn_context.py').write_text('def hook(agent, _query):\n    ext_prefetch_cache = ""\n' + OLD, encoding='utf-8')
        self.config = b'# preserve original on rollback\nmodel: test\nmemory:\n  provider: builtin\n'
        (self.home / 'config.yaml').write_bytes(self.config)
        (self.home / 'memories').mkdir()
        (self.home / 'memories/USER.md').write_text('legacy private profile', encoding='utf-8')

    def test_plan_is_readonly_and_install_disables_both_native_stores(self):
        plan = install_plan(self.home, self.root)
        self.assertEqual((self.home / 'config.yaml').read_bytes(), self.config)
        self.assertEqual(len(plan), 3)
        result = apply_install(self.home, self.root)
        import yaml
        config = yaml.safe_load((self.home / 'config.yaml').read_text())
        self.assertEqual(config['model'], 'test')
        self.assertEqual(config['memory'], {'provider': 'moyuan', 'memory_enabled': False, 'user_profile_enabled': False})
        self.assertIn(NEW, (self.root / 'agent/turn_context.py').read_text())
        self.assertEqual((self.home / 'memories/USER.md').read_text(), 'legacy private profile')
        self.assertEqual(apply_install(self.home, self.root)['changed'], 0)
        rollback(result['rollback_manifest'])
        self.assertEqual((self.home / 'config.yaml').read_bytes(), self.config)
        self.assertFalse((self.home / 'plugins/moyuan/__init__.py').exists())

    def test_incompatible_sdk_rejected_before_writes(self):
        (self.root / 'agent/turn_context.py').write_text('other code')
        with self.assertRaises(ValueError):
            apply_install(self.home, self.root)
        self.assertEqual((self.home / 'config.yaml').read_bytes(), self.config)

    def test_rollback_refuses_to_overwrite_subsequent_edits(self):
        result = apply_install(self.home, self.root)
        (self.home / 'config.yaml').write_text('later edit')
        with self.assertRaises(ValueError):
            rollback(result['rollback_manifest'])
        self.assertEqual((self.home / 'config.yaml').read_text(), 'later edit')

    def test_upgrade_21_and_22_preserves_crlf_and_rolls_back_exactly(self):
        path = self.root / 'agent/turn_context.py'
        for version, hook in zip(('2.1', '2.2'), (PUBLISHED_21, PUBLISHED_22)):
            with self.subTest(version=version):
                original = ('def hook(agent, _query):\n    ext_prefetch_cache = ""\n' + hook).replace('\n', '\r\n').encode()
                path.write_bytes(original)
                self.assertEqual(hook_kind(path.read_text()), version)
                result = apply_install(self.home, self.root)
                migrated = path.read_bytes()
                self.assertEqual(hook_kind(migrated.decode()), 'current')
                self.assertIn(b'\r\n', migrated)
                self.assertNotIn(b'\n', migrated.replace(b'\r\n', b''))
                self.assertEqual(apply_install(self.home, self.root)['changed'], 0)
                rollback(result['rollback_manifest'])
                self.assertEqual(path.read_bytes(), original)
                self.assertEqual((self.home / 'config.yaml').read_bytes(), self.config)

    def test_duplicate_or_partial_hooks_rejected_before_any_write(self):
        path = self.root / 'agent/turn_context.py'
        for hook in (NEW + NEW, PUBLISHED_21 + NEW, NEW.splitlines()[0] + '\n'):
            with self.subTest(hook=hook):
                path.write_text('def hook(agent, _query):\n' + hook)
                self.assertIsNone(hook_kind(path.read_text()))
                with self.assertRaises(ValueError):
                    apply_install(self.home, self.root)
                self.assertEqual((self.home / 'config.yaml').read_bytes(), self.config)

    def test_doctor_recognizes_legacy_hook_and_reports_migration(self):
        import io
        from contextlib import redirect_stdout
        from unittest.mock import patch
        from moyuan.cli import main
        (self.root / 'agent/turn_context.py').write_text('def hook(agent, _query):\n' + PUBLISHED_21)
        (self.home / 'config.yaml').write_text('memory:\n  provider: moyuan\n  memory_enabled: false\n  user_profile_enabled: false\n')
        output = io.StringIO()
        with patch('sys.argv', ['moyuan', 'doctor', '--home', str(self.home), '--root', str(self.root)]), redirect_stdout(output):
            main()
        result = json.loads(output.getvalue())
        self.assertTrue(result['mandatory_state_hook'])
        self.assertTrue(result['hook_migration_available'])
        self.assertEqual(result['hook_version'], '2.1')

    def test_complete_hook_in_string_does_not_grant_installation(self):
        path = self.root / 'agent/turn_context.py'
        for hook in (OLD, NEW, PUBLISHED_21, PUBLISHED_22):
            with self.subTest(hook=hook):
                documentation = 'HOOK_DOCUMENTATION = """\n' + hook + '"""\n'
                path.write_text(documentation, encoding='utf-8')
                self.assertIsNone(hook_kind(documentation))
                with self.assertRaises(ValueError):
                    apply_install(self.home, self.root)
                self.assertEqual((self.home / 'config.yaml').read_bytes(), self.config)
                self.assertFalse((self.home / 'plugins/moyuan/__init__.py').exists())

    def test_current_hook_in_invalid_python_is_rejected_before_writes(self):
        path = self.root / 'agent/turn_context.py'
        for prefix in ('def broken(\n', 'return\n'):
            with self.subTest(prefix=prefix):
                source = prefix + 'def hook(agent, _query):\n' + NEW
                path.write_text(source, encoding='utf-8')
                self.assertIsNone(hook_kind(source))
                with self.assertRaises(ValueError):
                    apply_install(self.home, self.root)
                self.assertEqual((self.home / 'config.yaml').read_bytes(), self.config)

    def test_migration_preserves_documented_old_hook_and_rollback_bytes(self):
        path = self.root / 'agent/turn_context.py'
        for hook in (OLD, PUBLISHED_21, PUBLISHED_22):
            with self.subTest(hook=hook):
                documentation = 'HOOK_DOCUMENTATION = """\n' + hook + '"""\n'
                original = (documentation + 'def hook(agent, _query):\n' + hook).replace('\n', '\r\n').encode()
                path.write_bytes(original)
                self.assertIsNotNone(hook_kind(original.decode()))
                result = apply_install(self.home, self.root)
                migrated = path.read_bytes()
                expected = (documentation + 'def hook(agent, _query):\n' + NEW).replace('\n', '\r\n').encode()
                self.assertEqual(migrated, expected)
                self.assertEqual(hook_kind(migrated.decode()), 'current')
                self.assertEqual(apply_install(self.home, self.root)['changed'], 0)
                rollback(result['rollback_manifest'])
                self.assertEqual(path.read_bytes(), original)
                self.assertEqual((self.home / 'config.yaml').read_bytes(), self.config)

    def test_documented_hook_cannot_hide_duplicate_real_hooks(self):
        source = 'DOCUMENTATION = """\n' + PUBLISHED_21 + '"""\n'
        source += 'def hook(agent, _query):\n' + NEW + NEW
        self.assertIsNone(hook_kind(source))
