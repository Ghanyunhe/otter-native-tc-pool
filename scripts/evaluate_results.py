#!/usr/bin/env python3
"""CPU-only, original-definition IC comparison of complete rolling task results."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import statistics
import sys
from types import SimpleNamespace

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT.parent / 'ic_eval_20261126/fast_A_source'
MANIFEST = ROOT.parent / 'ic_eval_20261126/prepared_smoke/data/manifest.json'
IC_DEPENDENCIES = ROOT.parent / 'ic_eval_20261126/ic_dependencies'


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def reject_constant(value):
    raise ValueError('nonfinite JSON number: ' + value)


def read_json(path):
    return json.loads(Path(path).read_text(), parse_constant=reject_constant)


def load_original():
    """Load the frozen CPU adapters without importing model/GPU initialization."""
    def module(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        result = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(result)
        return result
    verifier = module('otter_original_release_verifier', FROZEN / 'tools/run_ic_evaluation.py')
    release = verifier.verify_release()
    # Reuse the already installed IC runtime; do not install or substitute scipy.
    sys.path[:0] = [str(FROZEN), str(IC_DEPENDENCIES)]
    try:
        adapter = module('otter_original_rolling_statistics', FROZEN / 'model/joint_binning/rolling_ic.py')
    finally:
        sys.path.remove(str(FROZEN))
        sys.path.remove(str(IC_DEPENDENCIES))
    import numpy
    import scipy
    statistic = FROZEN / 'releases/ic_eval_v1_1' / release['entrypoints']['statistics']
    actual = Path(sys.modules[adapter.correlations.__module__].__file__).resolve()
    if actual != statistic.resolve():
        raise ValueError('statistics import resolved outside the frozen release')
    sources = [FROZEN / 'tools/run_ic_evaluation.py', FROZEN / 'model/joint_binning/rolling_ic.py',
               FROZEN / 'tools/joint_binning/prepare_rolling_ic.py',
               FROZEN / 'releases/ic_eval_v1_1/MANIFEST.json', statistic]
    return adapter, dict(statistics_version=adapter.STATISTICS_VERSION,
                        release_source_commit=release['source_commit'],
                        numpy_version=numpy.__version__, scipy_version=scipy.__version__,
                        scipy_source=str(Path(scipy.__file__).resolve()),
                        sources={str(path): digest(path) for path in sources})


def iter_array(path, chunk_size=1024 * 1024):
    """Read one path at a time; full trajectory arrays can exceed a gigabyte."""
    decoder = json.JSONDecoder(parse_constant=reject_constant)
    with Path(path).open() as stream:
        buffer = ''
        eof = False

        def fill():
            nonlocal buffer, eof
            part = stream.read(chunk_size)
            buffer += part
            eof = not part

        def ready():
            nonlocal buffer
            buffer = buffer.lstrip()
            while not buffer and not eof:
                fill()
                buffer = buffer.lstrip()

        ready()
        if not buffer.startswith('['):
            raise ValueError('trajectory JSON must be an array')
        buffer = buffer[1:]
        ready()
        first = True
        while not buffer.startswith(']'):
            if not first:
                if not buffer.startswith(','):
                    raise ValueError('missing trajectory array separator')
                buffer = buffer[1:]
                ready()
                if buffer.startswith(']'):
                    raise ValueError('trailing trajectory array comma')
            while True:
                try:
                    row, end = decoder.raw_decode(buffer)
                    break
                except json.JSONDecodeError as error:
                    if eof:
                        raise ValueError('invalid or truncated trajectory JSON') from error
                    fill()
            buffer = buffer[end:]
            yield row
            ready()
            first = False
        buffer = buffer[1:]
        ready()
        if buffer:
            raise ValueError('trailing trajectory JSON data')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def normalize_path(row, spec, case, anchor, horizons, original):
    for key, value in spec.items():
        require(row.get(key) == value, 'trajectory/input path identity mismatch: ' + key)
    require(spec['source_refs'] == case['source_refs'], 'path does not match prepared source identity')
    require(spec['security'] == case['venue'] + case['security'], 'security identity mismatch')
    result = row['result']
    require(result['initial_mid_tick'] == case['initial_mid_tick'], 'forecast/truth initial mid mismatch')
    absolute = {str(anchor + h) for h in horizons}
    require(set(result['observations']) == absolute, 'missing or unexpected horizon observation')
    require(set(row['horizon_covered']) == absolute, 'missing horizon coverage evidence')
    observations = {}
    for key, value in result['observations'].items():
        require(type(value['covered']) is bool and row['horizon_covered'][key] == value['covered'],
                'inconsistent physical horizon coverage')
        observations[int(key)] = SimpleNamespace(**value)
    adapted = original.path_from_rollout(SimpleNamespace(**{**result, 'observations': observations}),
                                         spec['path'], spec['model_seed'], anchor, horizons)
    events = row['events']
    require(isinstance(events, list) and len(events) == result['attempts'], 'missing attempt trace')
    executed = rejected = invalid_tokens = 0
    statuses = Counter()
    for index, event in enumerate(events, 1):
        require(event['attempt'] == index, 'attempt trace is reordered or incomplete')
        statuses[event['status']] += 1
        token = event['token']
        invalid_tokens += int(type(token) is not int or not 0 <= token < 49152)
        execution = event.get('execution')
        if execution is not None:
            require(execution['status'] == event['status'], 'event/execution status mismatch')
            executed += 1
            rejected += int(event['status'] != 'applied')
    require(executed == result['events'] and rejected == result['rejected'], 'event/rejection counters mismatch')
    require(len(row['refreshes']) == result['refreshes'], 'refresh trace/count mismatch')
    return adapted, dict(attempts=result['attempts'], events=executed, rejected=rejected,
                         invalid_tokens=invalid_tokens, refreshes=result['refreshes'],
                         statuses=dict(statuses), termination=result['termination'])


def load_arm(directory, manifest_path, original, repeat=1):
    directory = Path(directory).resolve()
    manifest_path = Path(manifest_path).resolve()
    paths = [directory / 'inputs.json', directory / f'repeat-{repeat}/result.json',
             directory / f'repeat-{repeat}/trajectories.json', manifest_path]
    hashes = {str(path): digest(path) for path in paths}
    inputs, result, manifest = map(read_json, (paths[0], paths[1], manifest_path))
    require(inputs['manifest_sha256'] == hashes[str(manifest_path)] and inputs['manifest'] == manifest,
            'prepared manifest hash/content mismatch')
    plan = inputs['plan']
    horizons = plan['horizons_ms']
    require(horizons == manifest['horizons_ms'] and horizons == [300000, 1800000], 'forecast horizons changed')
    require(plan['anchor_time_ms'] == manifest['anchor_time_ms'], 'forecast anchor changed')
    require(plan['absolute_horizons_ms'] == [plan['anchor_time_ms'] + h for h in horizons],
            'absolute horizon mismatch')
    seeds, selected = plan['path_seeds'], plan['sample_indices']
    require(seeds and len(set(seeds)) == len(seeds), 'duplicate or missing planned path seeds')
    require(selected and len(set(selected)) == len(selected), 'duplicate or missing selected cases')
    cases = {c['sample_index']: c for c in manifest['cases']}
    require(set(selected) <= set(cases), 'unknown prepared sample')
    for sample in selected:
        case = cases[sample]
        require(set(case['truth']) == {str(h) for h in horizons}, 'missing prepared truth horizon')
        require(manifest['truth_return_absolute_tolerance'] == 2 ** -22,
                'prepared truth alignment tolerance changed')
        for h, truth in case['truth'].items():
            audit, legacy = case['truth_audit'][h], case['legacy_truth'][h]
            require(original.return_reading(audit, case['initial_mid_tick']) == audit,
                    'native truth audit differs from its recorded midprice')
            require(audit['valid_forecast'] and legacy['input_applicable'] and legacy['truth_valid'],
                    'prepared truth is unavailable')
            require(abs(audit['return'] - legacy['truth_return']) <= manifest['truth_return_absolute_tolerance']
                    and truth == {**audit, 'return': legacy['truth_return']},
                    'prepared truth differs from the original aligned labels')
    specs = inputs['paths']
    require(len(specs) == plan['path_count'] == len(selected) * len(seeds), 'planned path count mismatch')
    by_id = {p['id']: p for p in specs}
    require(len(by_id) == len(specs), 'duplicate path ID')
    for sample in selected:
        members = [p for p in specs if p['case'] == sample]
        require({p['path'] for p in members} == set(range(len(seeds))), 'path indices differ from plan')
        require(all(p['seed'] == seeds[p['path']] for p in members), 'path seed differs from plan')
        require(len({p['model_seed'] for p in members}) == len(seeds)
                and len({p['simulator_seed'] for p in members}) == len(seeds), 'shared path RNG seed')
    require(result['complete'] is True and result['path_count'] == len(specs), 'incomplete full-task result')
    adapted, counts, seen = defaultdict(list), [], set()
    for row in iter_array(paths[2]):
        identity = row['id']
        require(identity in by_id and identity not in seen, 'unknown or duplicate trajectory ID')
        seen.add(identity)
        spec = by_id[identity]
        sample = spec['case']
        require(spec['horizons_ms'] == plan['absolute_horizons_ms'], 'path forecast horizons changed')
        converted, count = normalize_path(row, spec, cases[sample], plan['anchor_time_ms'], horizons, original)
        require(result['horizon_covered'].get(str(identity)) == row['horizon_covered'],
                'summary/path horizon coverage mismatch')
        adapted[sample].append(converted)
        counts.append(count)
    require(seen == set(by_id), 'missing trajectory paths')
    require(result['events'] == sum(c['events'] for c in counts), 'full-task event total mismatch')
    all_covered = all(t['covered'] for group in adapted.values() for p in group for t in p['targets'].values())
    require(result['all_horizons_covered'] == all_covered and all_covered, 'incomplete physical horizon coverage')
    require(result['termination_counts'] == dict(Counter(c['termination'] for c in counts)), 'termination counts mismatch')
    require(all(digest(path) == sha for path, sha in hashes.items()), 'evidence changed during evaluation')
    totals = {key: sum(c[key] for c in counts) for key in ('attempts', 'events', 'rejected', 'invalid_tokens', 'refreshes')}
    totals['rejection_rate_per_executed_event'] = totals['rejected'] / totals['events'] if totals['events'] else None
    totals['invalid_token_rate_per_attempt'] = totals['invalid_tokens'] / totals['attempts'] if totals['attempts'] else None
    totals['event_statuses'] = dict(sum((Counter(c['statuses']) for c in counts), Counter()))
    totals['terminations'] = result['termination_counts']
    return dict(directory=str(directory), inputs=inputs, paths=dict(adapted), counters=totals,
                evidence_sha256=hashes, seconds=result['seconds'], allocator=result['allocator'],
                binding=dict(directory=str(directory), repeat=repeat,
                    **{name: dict(path=str(path), sha256=hashes[str(path)])
                       for name, path in zip(('inputs', 'result', 'trajectories'), paths[:3])}))


def distribution(values):
    require(values and all(math.isfinite(x) for x in values), 'empty or nonfinite distribution')
    ordered = sorted(values)
    def quantile(p):
        at = (len(ordered) - 1) * p
        low = int(at)
        return ordered[low] + (ordered[min(low + 1, len(ordered) - 1)] - ordered[low]) * (at - low)
    return dict(n=len(values), mean=math.fsum(values) / len(values),
                sample_std=statistics.stdev(values) if len(values) > 1 else None,
                minimum=ordered[0], q05=quantile(.05), median=quantile(.5), q95=quantile(.95), maximum=ordered[-1])


def compare_arms(baseline, candidate, noise, manifest, original):
    arms = dict(baseline=baseline, candidate=candidate, reference_noise=noise)
    first = baseline['inputs']
    seed_fields = {'seed', 'model_seed', 'simulator_seed'}
    for name, arm in arms.items():
        other = arm['inputs']
        require(other['weights'] == first['weights'] and other['generation'] == first['generation'],
                'weights or generation configuration differs: ' + name)
        for field in ('sample_indices', 'horizons_ms', 'absolute_horizons_ms', 'anchor_time_ms', 'path_count'):
            require(other['plan'][field] == first['plan'][field], 'comparison plan mismatch: ' + field)
        key = lambda p: p['id']
        require([{k: v for k, v in p.items() if k not in seed_fields} for p in sorted(other['paths'], key=key)]
                == [{k: v for k, v in p.items() if k not in seed_fields} for p in sorted(first['paths'], key=key)],
                'comparison path/source identity mismatch')
    require(candidate['inputs']['paths'] == first['paths'], 'candidate must use the same path seeds as baseline')
    for field in seed_fields:
        require(not ({p[field] for p in first['paths']} & {p[field] for p in noise['inputs']['paths']}),
                'noise reference must use disjoint ' + field + ' values')
    cases = []
    selected = first['plan']['sample_indices']
    for case in manifest['cases']:
        if case['sample_index'] not in selected:
            continue
        cases.append({**case, 'paths': {name: arm['paths'][case['sample_index']] for name, arm in arms.items()}})
    horizon = first['plan']['horizons_ms']
    count = len(first['plan']['path_seeds'])
    stats = original.summarize_cases(cases, list(arms), horizon, path_count=count, min_valid_paths=count)
    deltas, distributions = [], []
    for h in horizon:
        matrix = {name: {row['date'] + '/' + row['venue'] + row['security']: row
                         for row in stats['matrix'] if row['model'] == name and row['horizon_ms'] == h}
                  for name in arms}
        for name in ('candidate', 'reference_noise'):
            differences = [row['score'] - matrix['baseline'][key]['score'] for key, row in matrix[name].items()
                           if row['valid'] and matrix['baseline'][key]['valid']]
            daily = {r['date']: r for r in stats['daily'] if r['model'] == name and r['horizon_ms'] == h
                     and r['scope'] == 'common_selected_models'}
            base_daily = {r['date']: r for r in stats['daily'] if r['model'] == 'baseline' and r['horizon_ms'] == h
                          and r['scope'] == 'common_selected_models'}
            deltas.append(dict(comparison=name + '-baseline', horizon_ms=h,
                stock_day_forecast_differences=distribution(differences) if differences else None,
                mean_absolute_forecast_difference_bps=math.fsum(abs(v) for v in differences) / len(differences) * 10000 if differences else None,
                daily_ic_differences=[dict(date=date, **{metric: row[metric] - base_daily[date][metric]
                    if row[metric] is not None and base_daily[date][metric] is not None else None
                    for metric in ('pearson_ic', 'rank_ic')}) for date, row in daily.items()]))
        for name, arm in arms.items():
            for sample, paths in arm['paths'].items():
                targets = [p['targets'][str(h)] for p in paths]
                values = [t['return'] for t in targets if t['valid_forecast']]
                distributions.append(dict(model=name, sample_index=sample, horizon_ms=h,
                    planned_paths=len(paths), valid_paths=len(values), invalid_paths=len(paths) - len(values),
                    returns=distribution(values) if values else None))
    invalid = sum(row['invalid_paths'] for row in distributions)
    return dict(status='complete_smoke_evaluation' if invalid == 0 and all(a['counters']['invalid_tokens'] == 0 for a in arms.values()) else 'anomaly',
                sample_scope=dict(stock_days=len(cases), dates=sorted({c['date'] for c in cases}),
                                  path_count_per_stock=count, min_valid_paths=count,
                                  path_seeds={name: arm['inputs']['plan']['path_seeds'] for name, arm in arms.items()}),
                statistics=stats, comparisons=deltas, return_distributions=distributions,
                counters={name: a['counters'] for name, a in arms.items()},
                noise_control='Independent-seed reference rollout; security-day mean forecasts compared on identical inputs.',
                limitations=['Bounded prepared cohort only; no market-wide or statistical equivalence claim.',
                             'One trading day cannot estimate across-day uncertainty or ICIR.',
                             'Descriptive noise control is not a business-tolerance or noninferiority test.',
                             'Execution/guardian and model correctness acceptance are verified separately.'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--noise-reference', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, default=MANIFEST)
    parser.add_argument('--repeat', type=int, default=1)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require(args.repeat > 0, 'repeat must be positive')
    require(not args.output.exists(), 'output already exists; preserve previous evidence')
    original, identity = load_original()
    arms = [load_arm(path, args.manifest, original, args.repeat)
            for path in (args.baseline, args.candidate, args.noise_reference)]
    report = compare_arms(*arms, read_json(args.manifest), original)
    report['method'] = identity
    report['arm_binding_version'] = 1
    report['arm_bindings'] = {role: arm['binding'] for role, arm in
                              zip(('baseline', 'candidate', 'reference_noise'), arms)}
    report['evidence_sha256'] = {path: sha for arm in arms for path, sha in arm['evidence_sha256'].items()}
    report['evaluator_sha256'] = digest(__file__)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
    print(json.dumps(dict(status=report['status'], output=str(args.output.resolve()),
                         stock_days=len(arms[0]['paths']), horizons=arms[0]['inputs']['plan']['horizons_ms'])))
    return 0 if report['status'] == 'complete_smoke_evaluation' else 2


if __name__ == '__main__':
    raise SystemExit(main())
