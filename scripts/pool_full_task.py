"""One complete 64-path arm per guardian invocation; no CUDA work on import."""
import gc
import importlib.util
import json
import math
import os
from pathlib import Path
import sys


def configuration(environ):
    arm = environ.get('OTTER_POOL_ARM', 'pool')
    backend = environ.get('OTTER_POOL_BACKEND', 'triton')
    if arm not in ('baseline', 'pool', 'instrumented'):
        raise ValueError('unknown complete-task arm')
    if backend not in ('native', 'triton'):
        raise ValueError('unknown pool backend')
    size = int(environ.get('OTTER_POOL_SIZE', '32'))
    offset = int(environ.get('OTTER_POOL_SEED_OFFSET', '0'))
    if size not in (32, 64) or not 0 <= offset <= 1_000_000_000:
        raise ValueError('invalid pool size or seed offset')
    return dict(arm=arm, backend=backend, pool_size=size, seed_offset=offset)


def driver_path(root, frozen, arm):
    if arm == 'instrumented':
        return frozen / 'src/timing_multi.py'
    if arm == 'baseline':
        return root / 'src/timing_multi.py'
    if arm == 'pool':
        return root / 'src/pool_timing.py'
    raise ValueError('unknown complete-task arm')


def driver_arguments(config, directory):
    args = ['otter_full_arm', '--output', str(directory), '--repeats', '1']
    if config['arm'] == 'pool':
        return args + ['--pool-size', str(config['pool_size']), '--backend', config['backend']]
    return args + ['--policy', 'sequential']


def validate_result(result, inputs, seeds):
    plan = inputs['plan']
    if (plan['path_count'] != 64 or plan['horizons_ms'] != [300000, 1800000]
            or plan['path_seeds'] != list(seeds)):
        raise RuntimeError('complete-task input or seed mismatch')
    horizons = {str(plan['anchor_time_ms'] + h) for h in plan['horizons_ms']}
    if ({str(h) for h in plan['absolute_horizons_ms']} != horizons
            or result.get('complete') is not True or result.get('path_count') != 64
            or result.get('all_horizons_covered') is not True
            or result.get('termination_counts') != {'horizons_covered': 64}):
        raise RuntimeError('full-horizon completion failed')
    coverage = result['horizon_covered']
    if set(coverage) != {str(i) for i in range(64)} or any(
            set(row) != horizons or any(v is not True for v in row.values())
            for row in coverage.values()):
        raise RuntimeError('per-path horizon coverage failed')
    if (result.get('cuda_synchronized_boundaries') is not True
            or result.get('final_observation_included') is not True):
        raise RuntimeError('complete-task timing boundaries missing')
    seconds = result['seconds']
    if (isinstance(seconds, bool) or not isinstance(seconds, (int, float))
            or not math.isfinite(seconds) or seconds <= 0
            or type(result['events']) is not int or result['events'] <= 0):
        raise RuntimeError('invalid complete-task timing or event count')


def execute_driver(output, config, driver):
    """Run one isolated module and restore process arguments/seeds on failure too."""
    directory = output / config['arm']
    original_argv, original_seeds = sys.argv, driver.SEEDS
    seeds = tuple(seed + config['seed_offset'] for seed in original_seeds)
    try:
        driver.SEEDS = seeds
        sys.argv = driver_arguments(config, directory)
        driver.main()
    finally:
        sys.argv, driver.SEEDS = original_argv, original_seeds
    result = json.loads((directory / 'repeat-1/result.json').read_text())
    inputs = json.loads((directory / 'inputs.json').read_text())
    warmup = json.loads((directory / 'warmup.json').read_text())
    validate_result(result, inputs, seeds)
    return dict(arm=config['arm'], result=str(directory.relative_to(output) / 'repeat-1/result.json'),
        inputs=str(directory.relative_to(output) / 'inputs.json'),
        seconds=result['seconds'], events=result['events'],
        events_per_second=result['events']/result['seconds'], coverage=True,
        allocator=result['allocator'], startup_seconds=warmup['seconds'],
        per_security=result['per_security'], maximum_active_paths=result['maximum_active_paths'],
        single_remaining_frozen_a_steps=result['single_remaining_frozen_a_steps'],
        actual_native_replay_batches=result['actual_native_replay_batches'],
        pool_statistics=result.get('pool_statistics'), path_seeds=list(seeds))


def run(output):
    config = configuration(os.environ)
    from launch_diagnosis import ROOT, ACCEPTED
    from payload_diagnosis import write_json
    source = driver_path(ROOT, ACCEPTED.parent, config['arm'])
    original_path = sys.path[:]
    try:
        sys.path[:0] = [str(ROOT / 'src'), str(ACCEPTED.parent / 'src')]
        spec = importlib.util.spec_from_file_location('_otter_complete_arm', source)
        driver = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(driver)
        summary = dict(status='in_progress', configuration=config, driver=str(source), arms=[],
            baseline='baseline: repaired sampling instrumentation; instrumented: original instance wrapper',
            limitation='One complete arm; repeated interleaved comparison and IC/noise evidence are separate.')
        write_json(output / 'full-progress.json', summary)
        summary['arms'].append(execute_driver(output, config, driver))
        summary['status'] = 'single_arm_full_horizon_complete'
        write_json(output / 'full-results.json', summary)
        import torch
        gc.collect()
        torch.cuda.empty_cache()
    finally:
        sys.path[:] = original_path
