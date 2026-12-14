"""Regression tests for receipt expiry in busy and upgraded databases."""
from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest

from moyuan import MemoryService
from moyuan.storage import RECEIPT_COLUMNS

NOW = 1_700_000_000
PURGE = 'DELETE FROM my_receipts WHERE at<?'


class ReceiptCleanupTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / 'receipts.db'

    def open_service(self):
        service = MemoryService(self.path, clock=lambda: NOW)
        self.addCleanup(service.shutdown)
        return service

    def test_empty_expiry_range_does_not_scan_ledger(self):
        self.open_service()
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executemany("INSERT INTO my_receipts VALUES(?, 'a', ?, '[]', 0)",
                           ((str(i), NOW - i) for i in range(10000)))
            steps = []
            db.set_progress_handler(lambda: steps.append(1) or 0, 100)
            try:
                self.assertEqual(db.execute(PURGE, (NOW - 86400,)).rowcount, 0)
            finally:
                db.set_progress_handler(None, 0)
            self.assertLess(len(steps), 10, 'empty expiry range walked the entire ledger')

    def test_stock_rowid_upgrade_keeps_receipts_and_expiry_index(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(f'CREATE TABLE my_receipts({RECEIPT_COLUMNS})')
            db.execute("INSERT INTO my_receipts VALUES('a', 'b', ?, '[]', 0)", (NOW,))
        self.open_service().shutdown()
        self.open_service()
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute('SELECT id FROM my_receipts').fetchall(), [('a',)])
            sql = db.execute("SELECT sql FROM sqlite_master WHERE name='my_receipts'").fetchone()[0]
            self.assertIn('WITHOUT ROWID', sql.upper())
            self.assertEqual([c[2] for c in db.execute("PRAGMA index_info('my_receipts_at')")], ['at'])

    def test_exact_boundary_and_single_use_after_reopening(self):
        service = self.open_service()
        before = service.context('room', 'a', 'hello')
        edge = service.context('room', 'a', 'hello')
        service.shutdown()
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute('UPDATE my_receipts SET at=? WHERE id=?', (NOW - 86401, before.receipt))
            db.execute('UPDATE my_receipts SET at=? WHERE id=?', (NOW - 86400, edge.receipt))
        service = self.open_service()
        service.context('room', 'b', 'hello')
        with closing(sqlite3.connect(self.path)) as db:
            self.assertIsNone(db.execute('SELECT id FROM my_receipts WHERE id=?',
                                         (before.receipt,)).fetchone())
        self.assertFalse(service.delivered('room', 'b', edge.receipt, 'wrong-owner'))
        self.assertTrue(service.delivered('room', 'a', edge.receipt, 'transport-1'))
        self.assertFalse(service.delivered('room', 'a', edge.receipt, 'transport-2'))


if __name__ == '__main__':
    unittest.main()
