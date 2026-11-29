import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location("audit_ledger", Path(__file__).resolve().parents[1] / "scripts/audit_ledger.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class LedgerAuditTests(unittest.TestCase):
    def test_held_with_clean_terminal_is_not_active(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "guard.jsonl"
            path.write_text(json.dumps({"event": "terminal", "clean": True,
                                        "reservation": {"id": "one"}}) + "\n")
            entry = {"id": "one", "label": directory, "status": "held", "charged_seconds": 1800}
            row = audit.reconcile({"launches": [entry]})[0]
            self.assertTrue(row["terminal"]["clean"])
            self.assertIsNone(row["error"])
            self.assertEqual(row["ledger_status"], "held")

    def test_missing_and_mismatched_terminal_are_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            entry = {"id": "one", "label": directory, "status": "held", "charged_seconds": 1800}
            self.assertIsNotNone(audit.reconcile({"launches": [entry]})[0]["error"])
            (Path(directory) / "guard.jsonl").write_text(
                json.dumps({"event": "terminal", "reservation": {"id": "other"}}) + "\n")
            self.assertIn("mismatch", audit.reconcile({"launches": [entry]})[0]["error"])
