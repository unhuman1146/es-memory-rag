"""Behavior at the cached snapshot, callback and durable receipt boundaries."""
import json
import multiprocessing
import os
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from contextlib import closing
from datetime import timezone
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfoNotFoundError

from moyuan import HumanMessage, MemoryService
from moyuan.adapters.chat_path import ChatPath
from moyuan.contracts import stable_id
from moyuan.retrieval import LocalLexicalAdapter
from moyuan.scripts import memory_engine

NOW = 1780000000


def hold_legacy_lock(path, acquired, release):
    # Use a separate file description and the pre-optimization byte/OS lock.
    with open(str(path) + '.lock', 'r+b') as stream:
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX)
        acquired.set()
        if not release.wait(10):
            raise TimeoutError('parent did not release test lock')


class HotContextTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / '.agent-tmp')
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / 'test.db'
        self.service = MemoryService(self.path, clock=lambda: NOW)
        self.addCleanup(self.service.shutdown)
        self.service.ingest(HumanMessage('m1', 'scope', 'author', '我住在泉州。', NOW - 1))
        self.service.drain()

    def query(self):
        return self.service.context('scope', 'author', '泉州', proactive=False)

    def test_receipts_are_committed_owned_and_single_use_with_expiry(self):
        owner = stable_id('scope', 'author')
        with closing(sqlite3.connect(self.path)) as audit:
            with audit:
                audit.execute('INSERT INTO my_receipts VALUES(?,?,?,?,0)', ('expired', owner, NOW-86401, '[]'))
            receipt = self.query().receipt
            row = audit.execute('SELECT owner,at,items,delivered FROM my_receipts WHERE id=?', (receipt,)).fetchone()
            self.assertEqual((row[0], row[1], row[3]), (owner, NOW, 0))
            mid, rev = audit.execute('SELECT id,revision FROM memories WHERE owner=?', (owner,)).fetchone()
            self.assertEqual(json.loads(row[2]), [{'id': mid, 'revision': rev}])
            self.assertIsNone(audit.execute("SELECT 1 FROM my_receipts WHERE id='expired'").fetchone())
            self.assertFalse(self.service.delivered('scope', 'outsider', receipt, 'wrong-owner'))
            self.assertTrue(self.service.delivered('scope', 'author', receipt, 'transport-1'))
            self.assertFalse(self.service.delivered('scope', 'author', receipt, 'transport-2'))
            with audit:
                audit.execute('UPDATE my_state SET blocked=1 WHERE owner=?', (owner,))
            self.assertEqual(self.query().receipt, '')
            self.assertEqual(self.service.context('scope', '', '泉州').receipt, '')
            self.assertEqual(audit.execute('SELECT count(*) FROM my_receipts').fetchone()[0], 1)

    def test_receipt_failure_rolls_back_insert_and_allows_retry(self):
        with closing(sqlite3.connect(self.path)) as audit:
            with audit:
                audit.execute('INSERT INTO my_receipts VALUES(?,?,?,?,0)', ('expired', 'test', NOW-86401, '[]'))
                audit.execute("""CREATE TRIGGER fail_cleanup BEFORE DELETE ON my_receipts
                              BEGIN SELECT RAISE(ABORT, 'test cleanup failure'); END""")
            with self.assertRaisesRegex(sqlite3.IntegrityError, 'test cleanup failure'):
                self.query()
            self.assertEqual(audit.execute('SELECT id FROM my_receipts').fetchall(), [('expired',)])
            with audit:
                audit.execute('DROP TRIGGER fail_cleanup')
            result = self.query()
            self.assertEqual(audit.execute('SELECT id FROM my_receipts').fetchall(), [(result.receipt,)])

    def test_external_reranker_observes_independent_revocation(self):
        observed = []
        path = self.path

        class RevokingAdapter(LocalLexicalAdapter):
            def rerank(self, query, candidates):
                observed.append(self.engine.db.in_transaction)
                with closing(sqlite3.connect(path, timeout=.3)) as writer, writer:
                    writer.execute('UPDATE memories SET deleted_at=? WHERE id=?', (NOW, candidates[0]['memory_id']))
                observed.append('committed')
                return super().rerank(query, candidates)

        self.assertIn('泉州', self.query().text)
        with patch.object(self.service, 'adapter_factory', RevokingAdapter):
            result = self.query()
        self.assertEqual(observed, [False, 'committed'])
        self.assertEqual(result.count, 0)
        self.assertNotIn('泉州', result.text)
        self.assertEqual(self.query().count, 0)

    def test_same_connection_change_during_render_invalidates_local_rows(self):
        original = ChatPath.render
        changed = []

        def render(path, injected, report):
            text = original(path, injected, report)
            if injected and not changed:
                mid = injected[0]['memory_id']
                path.engine.db.execute('UPDATE memories SET revision=revision+1 WHERE id=?', (mid,))
                changed.append(mid)
            return text

        with patch.object(ChatPath, 'render', render):
            result = self.query()
        self.assertEqual(len(changed), 1)
        self.assertEqual(result.count, 0)
        self.assertNotIn('泉州', result.text)
        self.assertIn('泉州', self.query().text)

    def test_rechecks_proactive_sensitivity_and_new_veto_each_turn(self):
        self.assertEqual(self.query().count, 1)
        owner = stable_id('scope', 'author')
        with closing(sqlite3.connect(self.path)) as writer:
            with writer:
                writer.execute('UPDATE memories SET emotion=? WHERE owner=?',
                               (json.dumps({'sensitive': True}), owner))
            self.assertEqual(self.service.context('scope', 'author', '泉州', proactive=True).count, 0)
            self.assertEqual(self.query().count, 1)
            state = json.loads(writer.execute('SELECT value FROM my_state WHERE owner=?', (owner,)).fetchone()[0])
            state['vetoes']['泉州'] = 'all'
            with writer:
                writer.execute('UPDATE my_state SET value=? WHERE owner=?', (json.dumps(state), owner))
        self.assertEqual(self.query().count, 0)

    def test_warm_lock_still_excludes_legacy_process(self):
        self.assertIn('泉州', self.query().text)
        ctx = multiprocessing.get_context('spawn')
        acquired, release = ctx.Event(), ctx.Event()
        child = ctx.Process(target=hold_legacy_lock, args=(self.path, acquired, release))
        child.start()
        try:
            self.assertTrue(acquired.wait(5))
            with ThreadPoolExecutor(1) as pool:
                pending = pool.submit(self.query)
                try:
                    with self.assertRaises(TimeoutError):
                        pending.result(.15)
                finally:
                    release.set()
                self.assertIn('泉州', pending.result(3).text)
        finally:
            release.set()
            child.join(5)
            if child.is_alive():
                child.terminate()
                child.join(3)
            code = child.exitcode
            child.close()
        self.assertEqual(code, 0)
        self.assertTrue(self.service.shutdown())
        lockfile = Path(str(self.path) + '.lock')
        lockfile.rename(lockfile.with_suffix('.released'))


class TimezoneTests(unittest.TestCase):
    def test_fallback_dates_real_zone_and_unknown_zone(self):
        memory_engine._policy_timezone.cache_clear()
        self.addCleanup(memory_engine._policy_timezone.cache_clear)

        def zone(name):
            if name == 'UTC':
                return timezone.utc
            raise ZoneInfoNotFoundError(name)

        with patch.object(memory_engine, 'ZoneInfo', side_effect=zone) as lookups:
            shanghai = {'timezone': 'Asia/Shanghai'}
            self.assertEqual(memory_engine.local_day(16*3600-1, shanghai), '1970-01-01')
            self.assertEqual(memory_engine.local_day(16*3600, shanghai), '1970-01-02')
            self.assertEqual(memory_engine.local_day(16*3600, {'timezone': 'UTC'}), '1970-01-01')
            with self.assertRaises(ZoneInfoNotFoundError):
                memory_engine.local_day(0, {'timezone': 'Invalid/Unknown'})
            self.assertEqual([c.args[0] for c in lookups.call_args_list], ['Asia/Shanghai', 'UTC', 'Invalid/Unknown'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
