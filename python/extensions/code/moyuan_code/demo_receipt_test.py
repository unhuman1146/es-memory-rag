"""Public integration test copied to the isolated receipt worktree."""
from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

import moyuan
from moyuan import HumanMessage, MemoryService
from moyuan.ai_hub import MemoryAgent


class ReceiptContract(unittest.TestCase):
    def test_acknowledgement(self):
        self.assertTrue(Path(moyuan.__file__).resolve().is_relative_to(Path(__file__).resolve().parent))
        now = 1780000000
        with TemporaryDirectory(prefix="receipts-") as directory:
            path = Path(directory) / "memory.db"
            service = MemoryService(path, clock=lambda: now)
            try:
                service.ingest(HumanMessage("event", "scope", "owner", "我住在泉州。", now - 1))
                service.drain()
                first = service.context("scope", "owner", "泉州", proactive=False)
                second = service.context("scope", "owner", "泉州", proactive=False)
                self.assertIn("泉州", first.text)
                self.assertNotEqual(first.receipt, second.receipt)
                with service.store.lock(), service.store.context_engine() as engine:
                    self.assertEqual(engine.db.execute("PRAGMA journal_mode").fetchone()[0], "wal")
                    self.assertEqual(engine.db.execute("PRAGMA synchronous").fetchone()[0], 2)
                with closing(sqlite3.connect(path)) as audit:
                    def delivered():
                        return audit.execute(
                            "SELECT delivered FROM my_receipts WHERE id = ?", (first.receipt,),
                        ).fetchone()

                    self.assertEqual(delivered(), (0,))
                    caller = MemoryAgent(service, None)
                    self.assertFalse(caller.acknowledge_delivery("scope", "other", first.receipt, "wrong"))
                    self.assertEqual(delivered(), (0,))
                    self.assertTrue(caller.acknowledge_delivery("scope", "owner", first.receipt, "sent"))
                    self.assertEqual(delivered(), (1,))
                    self.assertFalse(caller.acknowledge_delivery("scope", "owner", first.receipt, "repeat"))
            finally:
                service.shutdown()


if __name__ == "__main__":
    unittest.main(verbosity=2)
