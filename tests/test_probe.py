import copy
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from probe_contract import validate_protocol, validate_window, require_measured
from observe_diagnosis import terminal_ok
import launch_diagnosis as entry
import payload_diagnosis as payload


class ProbeTests(unittest.TestCase):
    def test_bounded_protocol(self):
        protocol = json.loads(entry.PROTOCOL.read_text())
        validate_protocol(protocol)
        for field, value in [('steps', 100000), ('repeats', True), ('batches',[32]), ('seed',-1)]:
            invalid = dict(protocol, **{field:value})
            with self.assertRaises(ValueError):
                validate_protocol(invalid)

    def test_intervals_are_not_added(self):
        row = dict(wall_ms=10, gpu_interval_ms=9, enqueue_ms=8, sync_wait_ms=2, steps=8, batch=16)
        self.assertIs(validate_window(row), row)
        for field, value in [('wall_ms',float('nan')), ('enqueue_ms',-1), ('sync_wait_ms',11)]:
            with self.assertRaises(ValueError):
                validate_window(dict(row, **{field:value}))

    def test_observer_requires_real_success(self):
        terminal = dict(returncode=0, source_unchanged=True, inputs_unchanged=True)
        resource = dict(attribution_proven=True, samples=2, errors=[])
        self.assertTrue(terminal_ok(terminal,resource))
        for bad in [dict(terminal,returncode=7),dict(terminal,inputs_unchanged=False),{}]:
            self.assertFalse(terminal_ok(bad,resource))
        for bad in [dict(resource,samples=0),dict(resource,errors=['query failed']),{}]:
            self.assertFalse(terminal_ok(terminal,bad))

    def test_no_gpu_before_live_guard(self):
        with patch.object(payload.accepted,'require_guard',side_effect=ValueError('no live guard')):
            with self.assertRaisesRegex(ValueError,'no live guard'):
                payload.validate('test-probe','short')
        with self.assertRaisesRegex(ValueError,'fixed short'):
            payload.validate('../outside','short')

    def test_manifest_tamper(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(entry,'ROOT',Path(tmp)):
            source=Path(tmp)/'source';source.write_text('version1')
            value={str(source):entry.file_digest(source)}
            manifest=entry.persist_manifest(value)
            with patch.dict(os.environ,{'TEST_MANIFEST':str(manifest)}):
                self.assertEqual(payload.read_manifest('TEST_MANIFEST'),value)
                source.write_text('version2')
                with self.assertRaisesRegex(ValueError,'file changed'):
                    payload.read_manifest('TEST_MANIFEST')

    def test_incomplete_measurement_rejected(self):
        for result in [{}, {'status':'measured','gpu_execution':False},
                       {'status':'measured','gpu_execution':True,'windows':[]}]:
            with self.assertRaises(ValueError):
                require_measured(result)

    def test_full_task_is_not_short_probe(self):
        with self.assertRaisesRegex(ValueError,'full-horizon'):
            entry.prepare('test-probe','full',True)

    def test_payload_interface_and_local_tracking(self):
        with patch.object(entry,'source_manifest',return_value={'source':'sha'}), \
             patch.object(entry,'input_manifest',return_value={'input':'sha'}), \
             patch.object(entry,'persist_manifest',return_value=Path('/manifest')), \
             patch.object(entry,'PYTHON',Path(sys.executable)):
            output,argv,env=entry.prepare('test-probe-interface','short',True)
        self.assertEqual(argv[-3:],['collect','test-probe-interface','short'])
        self.assertEqual(env['FORMAL_TRACKING_PYTHON'],sys.executable)
        self.assertEqual(env['OTTER_DIAGNOSIS_INPUTS_FILE'],'/manifest')
        self.assertTrue(entry.tracking_ready())


if __name__ == '__main__':
    unittest.main()
