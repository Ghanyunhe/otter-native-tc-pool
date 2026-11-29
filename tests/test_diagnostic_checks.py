import sys
import unittest
import json
import copy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from diagnostic_checks import logit_metrics, GraphEvents
from probe_contract import require_complete_diagnosis


class DiagnosticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Immutable real measurement fixture; tampering must not pass merely
        # because its top-level status is "measured".
        cls.evidence = json.loads((Path(__file__).resolve().parents[1] /
            'raw/measure-events-v3/probe-results.json').read_text())

    def test_real_measurement_contract(self):
        require_complete_diagnosis(self.evidence)

    def test_rejects_incomplete_or_failed_evidence(self):
        for defect in ('repeat', 'rng', 'calibration', 'overhead'):
            with self.subTest(defect=defect):
                changed = copy.deepcopy(self.evidence)
                if defect == 'repeat':
                    changed['windows'][-1] = changed['windows'][0]
                elif defect == 'rng':
                    changed['independent_sampling'][0]['checks']['unaffected_rng'] = False
                elif defect == 'calibration':
                    changed['full_model_calibration'][0]['rows'].pop()
                else:
                    changed['graph_profiles'][0]['pairs'].pop()
                with self.assertRaises(ValueError):
                    require_complete_diagnosis(changed)

    def test_metrics_broadcast_and_worst_row(self):
        import torch
        reference = torch.tensor([[1., 2., 3.], [1., 2., 6.]])
        result = logit_metrics(torch, reference[:1], reference)
        self.assertTrue(result['finite'])
        self.assertEqual(result['max_abs'], 3.)
        self.assertLess(result['cosine'], 1.)
        self.assertGreater(result['nrmse'], .5)

    def test_nonfinite_metrics_are_not_success(self):
        import torch
        x = torch.tensor([[float('nan'), 2.]])
        self.assertFalse(logit_metrics(torch, x, torch.ones_like(x))['finite'])

    def test_profile_rejects_overlap_and_missing_timestamps(self):
        class Event:
            def elapsed_time(self, other):
                return other
        recorder = object.__new__(GraphEvents)
        recorder.banks = {'full': [('total', Event(), 1.), ('ffn', Event(), 2.)]}
        with self.assertRaises(RuntimeError):
            recorder.read('full')
        recorder.banks['full'] = [('total', Event(), 0.)]
        with self.assertRaises(RuntimeError):
            recorder.read('full')
