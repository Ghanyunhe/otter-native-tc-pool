import functools
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / 'scripts'))
spec = importlib.util.spec_from_file_location('diagnosis', ROOT / 'scripts/launch_diagnosis.py')
entry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(entry)
from timing_budget import _Ledger, _provision


class EntryTests(unittest.TestCase):
    def test_preflight_failures(self):
        with self.assertRaisesRegex(RuntimeError, 'GPU disabled'):
            entry.prepare('test', 'short', False)
        for key in ('../bad', '', 'Upper', '/tmp/x'):
            with self.assertRaises(ValueError):
                entry.output_for(key)
        with tempfile.TemporaryDirectory() as name:
            with patch.object(entry, 'ROOT', Path(name)):
                (Path(name) / 'raw' / 'duplicate').mkdir(parents=True)
                with self.assertRaises(FileExistsError):
                    entry.output_for('duplicate')
        with patch.object(entry, 'PAYLOAD', ROOT / 'scripts/nonexistent-payload.py'):
            with self.assertRaisesRegex(FileNotFoundError, 'payload not implemented'):
                entry.prepare('test', 'short', True)

    def test_tracking_fails_closed(self):
        with patch.object(entry, 'prepare', return_value=(Path('/tmp/x'), [], {})), \
             patch.object(entry, 'OBSERVER', ROOT / 'scripts/nonexistent-observer.py'), \
             patch.object(entry.accepted, 'guard') as guard:
            with self.assertRaisesRegex(RuntimeError, 'tracking protocol'):
                entry.launch('test', 'short', True)
            guard.assert_not_called()

    def test_guard_binding(self):
        with patch.object(entry, 'prepare', return_value=(Path('/tmp/x'), ['fixture'], {})), \
             patch.object(entry, 'tracking_ready', return_value=True), \
             patch.object(entry.accepted, 'guard', return_value=0) as guard:
            self.assertEqual(entry.launch('test', 'short', True), 0)
            self.assertEqual(guard.call_args.kwargs, {'timeout': 1770, 'require_observer': True,
                                                      'idle_check': entry.accepted.idle})

    def test_guard_cpu_failures_and_budget(self):
        original = hashlib.sha256(entry.accepted.CANONICAL.read_bytes()).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger = root / 'ledger'
            _provision(ledger)
            factory = functools.partial(_Ledger, ledger)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES='')
            def busy():
                raise RuntimeError('busy GPU')
            self.assertEqual(entry.accepted.guard(root / 'busy', [sys.executable, '-c', 'pass'], env,
                             timeout=2, budget_factory=factory, idle_check=busy), 1)
            self.assertEqual(json.loads((ledger / 'ledger.json').read_text())['launches'], [])
            for name, code in [('observer', 'pass'), ('child', 'raise SystemExit(7)')]:
                ledger = root / (name + '-ledger')
                _provision(ledger)
                factory = functools.partial(_Ledger, ledger)
                rc = entry.accepted.guard(root / name, [sys.executable, '-c', code], env,
                                          timeout=2, budget_factory=factory, idle_check=lambda: None,
                                          require_observer=True)
                self.assertEqual(rc, 1)
                rows = [json.loads(s) for s in (root / name / 'guard.jsonl').read_text().splitlines()]
                self.assertTrue(rows[-1]['clean'])
                self.assertFalse(rows[-1]['normal'])
                launches = json.loads((ledger / 'ledger.json').read_text())['launches']
                self.assertEqual([x['charged_seconds'] for x in launches], [1800])
        self.assertEqual(original, hashlib.sha256(entry.accepted.CANONICAL.read_bytes()).hexdigest())

    def test_idle_rejects_busy(self):
        with patch.object(entry.accepted.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, '123\n', '')):
            with self.assertRaisesRegex(RuntimeError, 'existing compute process'):
                entry.accepted.idle()


if __name__ == '__main__':
    unittest.main()
