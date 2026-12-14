"""The first erasure retry must not depend on the machine uptime."""
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from moyuan import MemoryService


class FirstMaintenanceTests(unittest.TestCase):
    def test_first_maintenance_retries_before_five_minutes_of_uptime(self):
        with tempfile.TemporaryDirectory() as folder, patch("moyuan.service.time", wraps=time) as timer:
            timer.monotonic.return_value = 42.0
            db = Path(folder) / "startup.db"
            service = MemoryService(db, clock=lambda: 16 * 3600)
            try:
                with patch.object(service, "_compact", return_value=False):
                    service.forget("dm", "person")
                self.assertEqual(service.status()["erasure_pending"], 1)
                self.assertFalse(service.maintain())  # midnight in UTC+8
                self.assertEqual(service.status()["erasure_pending"], 0)
            finally:
                service.shutdown()

    def test_subsequent_retries_remain_throttled(self):
        with tempfile.TemporaryDirectory() as folder, patch("moyuan.service.time", wraps=time) as timer:
            timer.monotonic.return_value = 0.0
            service = MemoryService(Path(folder) / "retry.db", clock=lambda: 16 * 3600)
            try:
                with patch.object(service, "_compact", return_value=False) as compact:
                    service.forget("dm", "person")
                    compact.reset_mock()
                    service.maintain()
                    compact.assert_called_once()
                    timer.monotonic.return_value = 299.99
                    service.maintain()
                    compact.assert_called_once()
                timer.monotonic.return_value = 300.0
                service.maintain()
                self.assertEqual(service.status()["erasure_pending"], 0)
            finally:
                service.shutdown()
