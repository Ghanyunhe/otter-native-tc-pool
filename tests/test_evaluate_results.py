"""Evidence adaptation and missingness checks for the original IC evaluator."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import evaluate_results as evaluate


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def fixture(root, name, seed_offset=0, reverse=False):
    manifest_path = root / 'manifest.json'
    anchor, horizons, seeds = 1000, [300000, 1800000], [10 + seed_offset + i for i in range(3)]
    manifest = dict(anchor_time_ms=anchor, horizons_ms=horizons, cases=[], truth_return_absolute_tolerance=2 ** -22)
    specs, trajectories = [], []
    for sample in range(3):
        refs = dict(date='20251215', venue='SZ', security=f'{sample:06}')
        truth = {str(h): dict(covered=True, mid_tick=100 + sample * 10, reason=None,
                             valid_forecast=True, **{'return': (100 + sample * 10) / 100 - 1}) for h in horizons}
        manifest['cases'].append(dict(sample_index=sample, **refs, source_refs=refs,
            initial_mid_tick=100, truth=truth, truth_audit=copy.deepcopy(truth),
            legacy_truth={h: dict(input_applicable=True, truth_valid=True, truth_return=t['return'])
                          for h, t in truth.items()}))
        for path in range(3):
            identity = sample * 3 + path
            spec = dict(id=identity, case=sample, path=path, seed=seeds[path],
                        security='SZ' + refs['security'], source_refs=refs,
                        model_seed=1000 + sample * 3 + path + seed_offset,
                        simulator_seed=2000 + sample * 3 + path + seed_offset,
                        horizons_ms=[anchor + h for h in horizons])
            specs.append(spec)
            mid = 100 + (2 - sample if reverse else sample) * 3 + path
            observations = {str(anchor + h): dict(covered=True, mid_tick=mid, reason='ok') for h in horizons}
            events = [dict(attempt=1, token=10, status='applied', execution={'status': 'applied'}),
                      dict(attempt=2, token=20, status='no_cancel_candidate', execution={'status': 'no_cancel_candidate'}),
                      dict(attempt=3, token=30, status='horizons_covered', execution=None)]
            trajectories.append(dict(**spec, result=dict(initial_mid_tick=100, observations=observations,
                termination='horizons_covered', attempts=3, events=2, rejected=1, refreshes=0, final_time_ms=1800990),
                horizon_covered={k: True for k in observations}, events=events, refreshes=[]))
    if not manifest_path.exists():
        write(manifest_path, manifest)
    plan = dict(path_seeds=seeds, sample_indices=list(range(3)), path_count=9,
                anchor_time_ms=anchor, horizons_ms=horizons, absolute_horizons_ms=[anchor + h for h in horizons])
    inputs = dict(plan=plan, paths=specs, manifest=manifest, manifest_sha256=evaluate.digest(manifest_path),
                  weights={'sha256': 'fixed'}, generation={'temperature': 1})
    result = dict(complete=True, path_count=9, events=18, seconds=1.0, allocator={}, all_horizons_covered=True,
                  horizon_covered={str(p['id']): p['horizon_covered'] for p in trajectories},
                  termination_counts={'horizons_covered': 9})
    directory = root / name
    write(directory / 'inputs.json', inputs)
    write(directory / 'repeat-1/result.json', result)
    write(directory / 'repeat-1/trajectories.json', trajectories)
    return directory, manifest_path


class EvaluateResultsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original, cls.identity = evaluate.load_original()

    def test_original_definitions_and_independent_noise(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            baseline, manifest = fixture(root, 'baseline')
            candidate, _ = fixture(root, 'candidate', reverse=True)
            noise, _ = fixture(root, 'noise', seed_offset=10000)
            arms = [evaluate.load_arm(p, manifest, self.original) for p in (baseline, candidate, noise)]
            report = evaluate.compare_arms(*arms, evaluate.read_json(manifest), self.original)
            self.assertEqual(report['status'], 'complete_smoke_evaluation')
            self.assertEqual(self.identity['statistics_version'], 'first-ic-average-ties-v1')
            rows = [r for r in report['statistics']['daily'] if r['scope'] == 'common_selected_models']
            self.assertAlmostEqual(next(r for r in rows if r['model'] == 'candidate')['rank_ic'], -1)
            self.assertAlmostEqual(next(r for r in rows if r['model'] == 'baseline')['rank_ic'], 1)
            self.assertEqual(report['counters']['candidate']['rejected'], 9)
            self.assertEqual(report['counters']['candidate']['rejection_rate_per_executed_event'], .5)
            summary = report['statistics']['summary'][0]
            self.assertIsNone(summary['rank_ic']['icir_unannualized'])

    def test_same_seed_repeat_cannot_be_called_seed_noise(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            baseline, manifest = fixture(root, 'baseline')
            arm = evaluate.load_arm(baseline, manifest, self.original)
            with self.assertRaisesRegex(ValueError, 'noise reference must use disjoint'):
                evaluate.compare_arms(arm, arm, arm, evaluate.read_json(manifest), self.original)

    def test_missing_or_falsified_evidence_is_rejected(self):
        for defect in ('path', 'trace', 'events', 'coverage', 'initial_mid', 'manifest', 'source', 'seed', 'duplicate'):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as tmp:
                arm, manifest = fixture(Path(tmp), 'arm')
                file = arm / 'repeat-1/trajectories.json'
                data = evaluate.read_json(file)
                if defect == 'path':
                    data.pop()
                elif defect == 'trace':
                    data[0]['events'].pop()
                elif defect == 'events':
                    data[0]['result']['events'] += 1
                elif defect == 'coverage':
                    data[0]['result']['observations'].pop('301000')
                elif defect == 'initial_mid':
                    data[0]['result']['initial_mid_tick'] += 1
                elif defect == 'source':
                    data[0]['source_refs']['security'] = '999999'
                elif defect == 'seed':
                    data[0]['model_seed'] += 1
                elif defect == 'duplicate':
                    data[-1] = copy.deepcopy(data[0])
                elif defect == 'manifest':
                    manifest.write_text(manifest.read_text() + ' ')
                write(file, data)
                with self.assertRaises(ValueError):
                    evaluate.load_arm(arm, manifest, self.original)

    def test_one_sided_book_is_reported_not_silently_dropped(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            baseline, manifest = fixture(root, 'baseline')
            candidate, _ = fixture(root, 'candidate')
            noise, _ = fixture(root, 'noise', seed_offset=10000)
            file = candidate / 'repeat-1/trajectories.json'
            data = evaluate.read_json(file)
            data[0]['result']['observations']['301000'].update(mid_tick=None, reason='one_sided_book')
            write(file, data)
            arms = [evaluate.load_arm(p, manifest, self.original) for p in (baseline, candidate, noise)]
            report = evaluate.compare_arms(*arms, evaluate.read_json(manifest), self.original)
            self.assertEqual(report['status'], 'anomaly')
            row = next(r for r in report['statistics']['matrix'] if r['model'] == 'candidate' and r['horizon_ms'] == 300000)
            self.assertFalse(row['valid'])
            self.assertEqual(row['valid_paths'], 2)
            daily = next(r for r in report['statistics']['daily'] if r['model'] == 'candidate' and r['horizon_ms'] == 300000 and r['scope'] == 'common_selected_models')
            self.assertEqual(daily['reason'], 'fewer_than_three_stocks')

    def test_archived_float32_labels_are_preserved_with_original_alignment_bound(self):
        with tempfile.TemporaryDirectory() as tmp:
            arm_path, manifest_path = fixture(Path(tmp), 'arm')
            manifest = evaluate.read_json(manifest_path)
            inputs_path = arm_path / 'inputs.json'
            inputs = evaluate.read_json(inputs_path)
            for delta in (1e-8, 1e-3):
                target = manifest['cases'][1]
                expected = target['truth_audit']['300000']['return'] + delta
                target['truth']['300000']['return'] = expected
                target['legacy_truth']['300000']['truth_return'] = expected
                write(manifest_path, manifest)
                inputs.update(manifest=manifest, manifest_sha256=evaluate.digest(manifest_path))
                write(inputs_path, inputs)
                if delta == 1e-3:
                    with self.assertRaisesRegex(ValueError, 'original aligned labels'):
                        evaluate.load_arm(arm_path, manifest_path, self.original)
                else:
                    arm = evaluate.load_arm(arm_path, manifest_path, self.original)
                    cases = [{**c, 'paths': {'arm': arm['paths'][c['sample_index']]}} for c in manifest['cases']]
                    stats = self.original.summarize_cases(cases, ['arm'], [300000], path_count=3, min_valid_paths=3)
                    self.assertEqual(stats['matrix'][1]['truth_return'], expected)

    def test_streaming_boundaries_and_malformed_arrays(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'array.json'
            expected = [{'a': 'quote\\\\\"with unicode 中文', 'x': [1, 2]}, {'b': 3}]
            write(path, expected)
            self.assertEqual(list(evaluate.iter_array(path, chunk_size=3)), expected)
            for text in ('[{}', '[{},]', '[{} {}]', '[] garbage', '[{"x": NaN}]'):
                path.write_text(text)
                with self.assertRaises(ValueError):
                    list(evaluate.iter_array(path, chunk_size=2))


if __name__ == '__main__':
    unittest.main()
