import json
import logging
import tempfile
import unittest
from pathlib import Path

from app.logging_config import JsonLineFormatter, read_log_entries, redact
from app.security.auth import is_weak_password


class OperationalLoggingTests(unittest.TestCase):
    def test_redact_masks_credentials_and_bounds_values(self) -> None:
        value = redact({"password": "qwerty", "access_token": "secret", "job_id": "job-1", "message": "x" * 3000})
        self.assertEqual(value["password"], "[REDACTED]")
        self.assertEqual(value["access_token"], "[REDACTED]")
        self.assertEqual(value["job_id"], "job-1")
        self.assertLessEqual(len(value["message"]), 2001)
        self.assertNotIn("Bearer hidden", redact("authorization: Bearer hidden"))

    def test_read_log_entries_returns_newest_and_filters(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "application.jsonl"
            lines = [
                {"timestamp": "2026-01-01T00:00:00+00:00", "level": "INFO", "event": "old", "message": "old", "logger": "test"},
                {"timestamp": "2026-01-01T00:00:01+00:00", "level": "ERROR", "event": "job_failed", "message": "failed", "logger": "test"},
            ]
            path.write_text("\n".join(json.dumps(item) for item in lines) + "\n", encoding="utf-8")
            self.assertEqual(read_log_entries(path, limit=1)[0]["event"], "job_failed")
            self.assertEqual(read_log_entries(path, event="old")[0]["event"], "old")
            self.assertEqual(read_log_entries(path, level="error")[0]["event"], "job_failed")

    def test_formatter_emits_json_line(self) -> None:
        record = logging.LogRecord("test", logging.INFO, __file__, 1, "message", (), None)
        record.event_name = "test_event"
        record.context = {"job_id": "job-1"}
        item = json.loads(JsonLineFormatter().format(record))
        self.assertEqual(item["event"], "test_event")
        self.assertEqual(item["job_id"], "job-1")

    def test_bootstrap_password_policy_rejects_sample_and_short_values(self) -> None:
        self.assertTrue(is_weak_password("qwerty"))
        self.assertTrue(is_weak_password("short"))
        self.assertFalse(is_weak_password("a-long-unique-local-secret"))


if __name__ == "__main__":
    unittest.main()
