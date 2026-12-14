"""Regression coverage for 2.4.7 erasure routing and quoted boundaries."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from moyuan import HumanMessage, MemoryService
from moyuan.state import empty_state, update_state
from moyuan.language import quoted_ranges


class BoundaryTests(unittest.TestCase):
    def test_confirmation_on_its_own_line(self):
        for tail in ('好吗', '行吗', '可以吗', '好不好', '行不行'):
            with self.subTest(tail=tail):
                state = update_state(empty_state(), '不要再提“旅行”')
                self.assertEqual(update_state(state, '“旅行”可以聊了\n' + tail + '？'), state)
                self.assertEqual(update_state(state, '“旅行”可以聊了')['vetoes'], {})

    def test_ambiguous_topic_requires_quotes(self):
        both = update_state(empty_state(), '不要再提“项目”。不要再提“项目现在”')
        self.assertEqual(update_state(both, '项目现在可以聊了'), both)
        shorter = update_state(both, '“项目现在”可以聊了')
        self.assertEqual(shorter['vetoes'], {'项目': 'all'})
        self.assertFalse(update_state(shorter, '项目现在可以聊了')['vetoes'])
        longer = update_state(both, '“项目”可以聊了')
        self.assertFalse(update_state(longer, '项目现在可以聊了')['vetoes'])

    def test_span_reads_are_linear(self):
        class Counted(list):
            reads = 0

            def __iter__(self):
                for value in super().__iter__():
                    self.reads += 1
                    yield value

            def __getitem__(self, index):
                self.reads += 1
                return super().__getitem__(index)

        text = '书摘“甲”。' * 100 + '不要再提“旅行”'
        spans = Counted(quoted_ranges(text))
        with patch('moyuan.state.quoted_ranges', side_effect=lambda value: spans if value == text else quoted_ranges(value)):
            self.assertEqual(update_state(empty_state(), text)['vetoes'], {'旅行': 'all'})
        self.assertLess(spans.reads, 8 * len(spans))


class ErasureTests(unittest.TestCase):
    def test_retry_needs_original_backend_and_does_not_stall_other_jobs(self):
        from moyuan.contracts import stable_id

        # Keep maintenance in the same day as the two synthetic events at 100 and 200.
        # Otherwise ordinary retention can legitimately delete the second user's record.
        def fixture_clock():
            return 201

        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'profile.db'
            local = MemoryService(path, clock=fixture_clock)
            local.ingest(HumanMessage('one', 'dm', 'u', '我喜欢咖啡', 100))
            local.drain()
            calls = []
            class Adapter:
                def delete(self, mid):
                    calls.append(mid)
                    return True

            def unavailable(engine):
                raise OSError('offline')

            origin = MemoryService(path, clock=fixture_clock, adapter_factory=unavailable, erasure_backend_id='collection-a')
            self.assertEqual(origin.forget('dm', 'u'), 1)
            wrong = MemoryService(path, clock=fixture_clock, adapter_factory=lambda e: Adapter(), erasure_backend_id='collection-b')
            for service in (local, wrong):
                service.maintain(force=True)
                self.assertEqual(service.status()['erasure_pending'], 1)
                self.assertGreater(service.status()['index_pending'], 0)
            self.assertFalse(calls)
            local.ingest(HumanMessage('two', 'dm', 'other', '我喜欢喝茶', 200))
            local.drain()
            with local.store.engine() as e:
                self.assertEqual(e.outbox(), [])
            right = MemoryService(path, clock=fixture_clock, adapter_factory=lambda e: Adapter(), erasure_backend_id='collection-a')
            right.maintain(force=True)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls, [stable_id(stable_id('dm', 'u', 'one'), 0)])
            self.assertEqual(right.status()['erasure_pending'], 0)
            with right.store.engine() as e:
                self.assertFalse(e.db.execute('SELECT 1 FROM outbox WHERE memory_id=? AND ack=0', (calls[0],)).fetchone())

    def test_migrate_and_bind_one_legacy_task(self):
        import sqlite3
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'old.db'
            db = sqlite3.connect(path)
            with db:
                db.execute("""CREATE TABLE my_erasures(id TEXT PRIMARY KEY, owner TEXT,
                    memory_ids TEXT, inbox_rowid INTEGER, events_rowid INTEGER,
                    main_done INTEGER, error TEXT)""")
                db.execute("INSERT INTO my_erasures VALUES('old','owner','[]',0,0,1,'')")
            db.close()
            local = MemoryService(path)
            local.maintain(force=True)
            self.assertEqual(local.status()['erasure_pending'], 1)
            self.assertTrue(local.bind_unidentified_erasure('old'))
            self.assertFalse(local.bind_unidentified_erasure('old'))
            local.maintain(force=True)
            self.assertEqual(local.status()['erasure_pending'], 0)

    def test_confirmed_task_only_needs_local_compaction_after_restart(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'profile.db'
            class Adapter:
                pass
            service = MemoryService(path, adapter_factory=lambda e: Adapter(), erasure_backend_id='index')
            with patch.object(service, '_compact', return_value=False):
                service.forget('dm', 'u')
            self.assertEqual(service.status()['erasure_pending'], 1)
            local = MemoryService(path)
            local.maintain(force=True)
            self.assertEqual(local.status()['erasure_pending'], 0)
