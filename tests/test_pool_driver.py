import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT.parent / 'native_batch_continuous_20261128'
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src'), str(FROZEN / 'src')]
import pool_full_task
import pool_timing


def specimen(seeds):
    inputs = {'plan': dict(path_count=64, horizons_ms=[300000, 1800000],
        anchor_time_ms=39000000, absolute_horizons_ms=[39300000, 40800000],
        path_seeds=list(seeds))}
    result = dict(complete=True, path_count=64, all_horizons_covered=True,
        horizon_covered={str(i): {'39300000': True, '40800000': True} for i in range(64)},
        termination_counts={'horizons_covered': 64}, cuda_synchronized_boundaries=True,
        final_observation_included=True, seconds=20.0, events=2000, allocator={},
        per_security={}, maximum_active_paths=32, single_remaining_frozen_a_steps=2,
        actual_native_replay_batches={'32': 3})
    return inputs, result


class PoolDriverTests(unittest.TestCase):
    def test_refresh_discards_borrowed_cache_without_mutating_arguments(self):
        encoded, device = object(), object()
        borrowed = SimpleNamespace(generation=4, key=object())
        values = [encoded, device, borrowed]
        before = values[:]
        fresh = object()
        calls = []
        def start(*args, **kwargs):
            calls.append((args, kwargs))
            return 'logits', fresh
        result = pool_timing.start_fresh(start, values)
        self.assertEqual(calls, [((encoded, device), {'reuse_cache': None})])
        self.assertIs(result[1], fresh)
        self.assertEqual(values, before)
        self.assertTrue(all(actual is expected for actual, expected in zip(values, before)))
        self.assertEqual(borrowed.generation, 4)

    def test_refresh_without_prior_cache_explicitly_requests_fresh_state(self):
        encoded, device = object(), object()
        values = (encoded, device)
        calls = []
        def start(*args, **kwargs):
            calls.append((args, kwargs))
            raise RuntimeError('injected prefill failure')
        with self.assertRaisesRegex(RuntimeError, 'injected prefill failure'):
            pool_timing.start_fresh(start, values)
        self.assertEqual(calls, [((encoded, device), {'reuse_cache': None})])
        self.assertIs(values[0], encoded)
        self.assertIs(values[1], device)

    def test_refresh_rejects_unexpected_arity_before_calling_model(self):
        calls = []
        def start(*args, **kwargs):
            calls.append((args, kwargs))
        for count in (0, 1, 4, 5):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, 'start arguments'):
                pool_timing.start_fresh(start, tuple(object() for _ in range(count)))
        self.assertEqual(calls, [])

    def test_admission_enforces_capacity_and_case_limit(self):
        for size in (32, 64):
            active = next_case = 0
            while pool_timing.cohort_admissible(size, active, next_case):
                active += 16
                next_case += 1
            self.assertEqual(active, size)
            self.assertFalse(pool_timing.cohort_admissible(size, active - 15, next_case))
            self.assertEqual(pool_timing.cohort_admissible(size, active - 16, next_case), size == 32)
            self.assertFalse(pool_timing.cohort_admissible(size, 0, 4))
        for values in [(16, 0, 0), (32, 33, 0), (64, -1, 0), (64, 0, 5)]:
            with self.assertRaises(ValueError):
                pool_timing.cohort_admissible(*values)

    def test_workload_identity_matches_corrected_baseline(self):
        spec = importlib.util.spec_from_file_location('_pool_test_baseline', ROOT / 'src/timing_multi.py')
        baseline = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(baseline)
        manifest = {'anchor_time_ms': 39000000}
        samples = [{'source_refs': ['security', i]} for i in range(4)]
        def seed_function(seed, source, purpose):
            return [seed, source, purpose]
        plan = pool_timing.make_plan(manifest)
        self.assertEqual(plan, baseline.make_plan(manifest))
        actual = pool_timing.path_specs(plan, samples, seed_function)
        self.assertEqual(actual, baseline.path_specs(plan, samples, seed_function))
        self.assertEqual([p['id'] for p in actual], list(range(64)))
        self.assertEqual(plan['horizons_ms'][-1], 1800000)

    def test_config_and_driver_routing(self):
        for arm in ('baseline', 'instrumented', 'pool'):
            config = pool_full_task.configuration({'OTTER_POOL_ARM': arm,
                'OTTER_POOL_SIZE': '64', 'OTTER_POOL_BACKEND': 'native',
                'OTTER_POOL_SEED_OFFSET': '1000'})
            path = pool_full_task.driver_path(ROOT, FROZEN, arm)
            self.assertTrue(path.is_file())
            argv = pool_full_task.driver_arguments(config, Path('/tmp/arm'))
            if arm == 'pool':
                self.assertIn('--pool-size', argv)
                self.assertNotIn('--policy', argv)
            else:
                self.assertEqual(argv[-2:], ['--policy', 'sequential'])
        self.assertNotEqual(pool_full_task.driver_path(ROOT, FROZEN, 'baseline'),
                            pool_full_task.driver_path(ROOT, FROZEN, 'instrumented'))
        for env in ({'OTTER_POOL_ARM': 'other'}, {'OTTER_POOL_BACKEND': 'torch'},
                    {'OTTER_POOL_SIZE': '16'}, {'OTTER_POOL_SEED_OFFSET': '-1'},
                    {'OTTER_POOL_SEED_OFFSET': 'nonsense'}):
            with self.assertRaises(ValueError):
                pool_full_task.configuration(env)

    def test_summary_cannot_hide_missing_path_or_horizon(self):
        seeds = tuple(range(16))
        inputs, result = specimen(seeds)
        pool_full_task.validate_result(result, inputs, seeds)
        bad = copy.deepcopy(result)
        del bad['horizon_covered']['63']
        with self.assertRaisesRegex(RuntimeError, 'per-path'):
            pool_full_task.validate_result(bad, inputs, seeds)
        bad = copy.deepcopy(result)
        bad['horizon_covered']['63']['40800000'] = False
        with self.assertRaisesRegex(RuntimeError, 'per-path'):
            pool_full_task.validate_result(bad, inputs, seeds)
        bad = copy.deepcopy(result)
        bad['termination_counts'] = {'horizons_covered': 63, 'max_events': 1}
        with self.assertRaisesRegex(RuntimeError, 'completion'):
            pool_full_task.validate_result(bad, inputs, seeds)

    def test_validation_rejects_changed_seeds_timing_and_task(self):
        seeds = tuple(range(16))
        inputs, result = specimen(seeds)
        for name, value in [('seconds', float('nan')), ('events', 0),
                            ('cuda_synchronized_boundaries', False),
                            ('final_observation_included', False)]:
            with self.subTest(name=name), self.assertRaises(RuntimeError):
                pool_full_task.validate_result(dict(result, **{name: value}), inputs, seeds)
        with self.assertRaisesRegex(RuntimeError, 'seed mismatch'):
            pool_full_task.validate_result(result, inputs, tuple(range(1, 17)))
        changed = copy.deepcopy(inputs)
        changed['plan']['horizons_ms'][-1] = 300000
        with self.assertRaisesRegex(RuntimeError, 'input or seed'):
            pool_full_task.validate_result(result, changed, seeds)

    def test_execute_restores_seed_and_arguments_on_failure(self):
        original_argv = sys.argv
        driver = SimpleNamespace(SEEDS=(12, 13))
        def fail():
            self.assertEqual(driver.SEEDS, (112, 113))
            self.assertIn('--pool-size', sys.argv)
            raise RuntimeError('injected failure')
        driver.main = fail
        config = pool_full_task.configuration({'OTTER_POOL_SEED_OFFSET': '100'})
        with tempfile.TemporaryDirectory() as temp, self.assertRaisesRegex(RuntimeError, 'injected'):
            pool_full_task.execute_driver(Path(temp), config, driver)
        self.assertIs(sys.argv, original_argv)
        self.assertEqual(driver.SEEDS, (12, 13))

    def test_execute_records_actual_events_and_seed_offset(self):
        original_argv = sys.argv
        driver = SimpleNamespace(SEEDS=tuple(range(16)))
        def produce():
            directory = Path(sys.argv[sys.argv.index('--output') + 1])
            (directory / 'repeat-1').mkdir(parents=True)
            inputs, result = specimen(driver.SEEDS)
            (directory / 'inputs.json').write_text(json.dumps(inputs))
            (directory / 'repeat-1/result.json').write_text(json.dumps(result))
            (directory / 'warmup.json').write_text(json.dumps({'seconds': 3.0}))
        driver.main = produce
        config = pool_full_task.configuration({'OTTER_POOL_ARM': 'baseline',
                                             'OTTER_POOL_SEED_OFFSET': '100'})
        with tempfile.TemporaryDirectory() as temp:
            result = pool_full_task.execute_driver(Path(temp), config, driver)
        self.assertEqual(result['path_seeds'], list(range(100, 116)))
        self.assertEqual(result['events_per_second'], 100.0)
        self.assertEqual(result['startup_seconds'], 3.0)
        self.assertEqual(result['result'], 'baseline/repeat-1/result.json')
        self.assertEqual(driver.SEEDS, tuple(range(16)))
        self.assertIs(sys.argv, original_argv)


if __name__ == '__main__':
    unittest.main()
