"""Regression tests for the lifetime of the authority DB used by context()."""
import multiprocessing
import sqlite3
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from moyuan import HumanMessage, MemoryService
from moyuan.retrieval import LocalLexicalAdapter


def correct_in_separate_process(path):
    writer = MemoryService(path, clock=lambda: 1780000000)
    try:
        writer.ingest(HumanMessage('new-address','demo','u1','我现在住在福州。',1780000000))
        writer.drain()
    finally:
        writer.shutdown()


class ConnectionReuseTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / 'test.db'
        self.service = self.new_service()
        self.put(self.service, 'u1', '1', '我住在泉州。')

    def new_service(self):
        service = MemoryService(self.path, clock=lambda: 1780000000)
        self.addCleanup(service.shutdown)
        return service

    def put(self, service, user, mid, text):
        service.ingest(HumanMessage(mid, 'demo', user, text, 1779999999))
        service.drain()

    def query(self, user='u1', term='泉州'):
        return self.service.context('demo', user, term, proactive=False)

    def test_warm_context_never_reopens_and_releases_handle_at_shutdown(self):
        connects = []
        connect = sqlite3.connect
        def traced(path, *args, **kwargs):
            db = connect(path,*args,**kwargs)
            connects.append(db)
            return db
        with patch('sqlite3.connect', side_effect=traced):
            first = self.query()
            self.assertIn('泉州', first.text)
            cold = len(connects)
            self.assertEqual(cold, 1)
            for _ in range(4):
                result = self.query()
                self.assertEqual(result.text,first.text)
                self.assertNotEqual(result.receipt,first.receipt)
            self.assertEqual(len(connects),cold)
        with self.service.store.engine() as audit:
            self.assertEqual(audit.db.execute('select count(*) from my_receipts').fetchone()[0],5)
        db, = connects
        self.assertEqual(db.execute('pragma synchronous').fetchone()[0],2)
        self.assertEqual(db.execute('pragma secure_delete').fetchone()[0],1)
        self.assertTrue(self.service.shutdown())
        with self.assertRaises(sqlite3.ProgrammingError):
            db.execute('select 1')
        # shutdown historically allows a later start or synchronous call.
        self.assertEqual(self.query().text,first.text)

    def test_concurrent_readers_worker_and_foreign_user_isolation(self):
        self.put(self.service,'u2','2','我住在杭州。')
        self.query()
        self.service.start()
        barrier = threading.Barrier(4)
        def read(i):
            user, term, other = ('u1','泉州','杭州') if i%2 else ('u2','杭州','泉州')
            barrier.wait(timeout=5)
            receipts = []
            for _ in range(4):
                answer = self.query(user,term)
                self.assertIn(term,answer.text)
                self.assertNotIn(other,answer.text)
                receipts.append(answer.receipt)
            return receipts
        with ThreadPoolExecutor(max_workers=4) as pool:
            receipts = [r for batch in pool.map(read,range(4)) for r in batch]
        self.assertEqual(len(set(receipts)),16)
        self.assertTrue(self.service.shutdown())

    def test_another_service_can_correct_and_physically_forget_while_cache_idle(self):
        self.assertIn('泉州',self.query().text)
        writer = self.new_service()
        self.put(writer,'u1','2','我现在住在厦门。')
        self.assertIn('厦门',self.query(term='厦门').text)
        self.assertGreater(writer.forget('demo','u1'),0)
        self.assertEqual(writer.status()['erasure_pending'],0)
        self.assertEqual(self.query(term='厦门').count,0)
        self.assertNotIn('厦门',self.query(term='厦门').text)

    def test_failed_request_does_not_leak_a_transaction_into_the_next(self):
        self.query()
        def broken(engine):
            engine.db.execute("insert into my_settings values('partial-context-test','1')")
            raise RuntimeError('abort request')
        with patch.object(self.service,'adapter_factory',broken):
            with self.assertRaisesRegex(RuntimeError,'abort request'):
                self.query()
        self.assertIn('泉州',self.query().text)
        with self.service.store.engine() as audit:
            self.assertIsNone(audit.db.execute("select value from my_settings where key='partial-context-test'").fetchone())

    def test_other_process_commit_visible_to_existing_connection(self):
        self.assertIn('泉州',self.query().text)
        proc = multiprocessing.get_context('spawn').Process(target=correct_in_separate_process,args=(self.path,))
        proc.start()
        try:
            proc.join(12)
            self.assertEqual(proc.exitcode,0)
        finally:
            if proc.is_alive():
                proc.terminate()
                proc.join(5)
            proc.close()
        self.assertIn('福州',self.query(term='福州').text)

    def test_shutdown_waits_for_an_active_borrow(self):
        entered, closing, release = (threading.Event() for _ in range(3))
        store = self.service.store
        close = store.close_context_engine
        seen = []
        def factory(engine):
            seen.append(engine.db)
            entered.set()
            self.assertTrue(release.wait(5))
            return LocalLexicalAdapter(engine)
        def close_observed():
            closing.set()
            close()
        with patch.object(self.service,'adapter_factory',factory), patch.object(store,'close_context_engine',close_observed):
            with ThreadPoolExecutor(max_workers=2) as pool:
                read = pool.submit(self.query)
                try:
                    self.assertTrue(entered.wait(5))
                    stop = pool.submit(self.service.shutdown)
                    self.assertTrue(closing.wait(5))
                finally:
                    release.set()
                self.assertIn('泉州',read.result(timeout=5).text)
                self.assertTrue(stop.result(timeout=5))
        with self.assertRaises(sqlite3.ProgrammingError):
            seen[0].execute('select 1')


if __name__ == '__main__':
    unittest.main(verbosity=2)
