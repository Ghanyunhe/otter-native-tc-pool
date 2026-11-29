#!/usr/bin/env python3
"""Assemble final direct-execution evidence only from complete measured runs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT / 'reports'), str(ROOT / 'scripts')]


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def relative(path):
    path = Path(path)
    resolved = (path if path.is_absolute() else ROOT / path).resolve()
    require(resolved.is_relative_to(ROOT), 'run/report must be inside the direct workspace')
    return str(resolved.relative_to(ROOT))


def checked_hashes(mapping):
    require(isinstance(mapping, dict) and mapping, 'empty evidence hash mapping')
    for path, expected in mapping.items():
        require(digest(ROOT / path) == expected, 'evidence hash mismatch: ' + path)


def guard_window(run):
    records = [json.loads(line) for line in (ROOT / run / 'guard.jsonl').read_text().splitlines()]
    starts = [r for r in records if r.get('event') == 'guard_ready']
    ends = [r for r in records if r.get('event') == 'terminal']
    require(len(starts) == len(ends) == 1, 'missing or duplicate guardian terminal: ' + run)
    require(starts[0]['monotonic'] < ends[0]['monotonic'], 'invalid guardian ordering: ' + run)
    return starts[0]['monotonic'], ends[0]['monotonic'], ends[0]


def load_full(run, *, current=True):
    from verify_direct import full_run, artifact_coverage
    run = relative(run)
    summary, result, inputs = full_run(run, current=current)
    arm = summary['arms'][0]
    start, end, terminal = guard_window(run)
    resource = read(ROOT / run / 'resource-summary.json')
    metrics = dict(run=run, arm=arm['arm'], configuration=summary['configuration'],
        artifact_provenance=artifact_coverage(run),
        scheduler_variant=summary.get('scheduler_variant', 'contiguous_fixed_slots' if arm['arm'] == 'pool' else 'sequential'),
        seconds=result['seconds'], events=result['events'], events_per_second=result['events'] / result['seconds'],
        startup_seconds=arm['startup_seconds'],
        startup_scope='Independent driver warmup only; full model/input loading and disk serialization are outside this interval and inside guardian elapsed time.',
        guard_elapsed_seconds=terminal['elapsed'],
        allocator=result['allocator'], sampled_peak_process_mib=resource['sampled_peak_process_mib'],
        memory_sampling_scope=resource['measure'], maximum_active_paths=result['maximum_active_paths'],
        per_security=result['per_security'], timings=result['timings'],
        tail=dict(single_remaining_frozen_a_steps=result['single_remaining_frozen_a_steps'],
                  native_singleton_steps=result.get('native_singleton_steps'),
                  single_graph_preparations=len(result.get('single_graph_preparations', [])),
                  note='Step counts and per-security completion latency; tail wall time was not independently isolated.'),
        graph_replays=result['graph_replays'], actual_native_replay_batches=result['actual_native_replay_batches'],
        pool_statistics=result.get('pool_statistics'), all_horizons_covered=result['all_horizons_covered'],
        path_count=result['path_count'], termination_counts=result['termination_counts'],
        timing_scope=inputs['timing_scope'], guardian_start=start, guardian_end=end,
        canonical_reservation=terminal['reservation'])
    names = ['full-results.json', 'guard.jsonl', 'collect-terminal.json', 'observer-terminal.json',
             'resource-summary.json', 'source-manifest.json', 'source-manifest-after.json',
             'input-manifest.json', 'input-manifest-after.json', arm['result'], arm['inputs'],
             str(Path(arm['inputs']).parent / 'warmup.json'),
             str(Path(arm['result']).parent / 'trajectories.json')]
    cleanup = str(Path(arm['result']).parent / 'pool-cleanup.json')
    if arm['arm'] == 'pool':
        names.append(cleanup)
        names.append(str(Path(arm['inputs']).parent / 'dispatches.json'))
    return dict(summary=summary, result=result, inputs=inputs, metrics=metrics,
                files=[str(Path(run) / name) for name in names])


def candidate_signature(arm):
    config = arm['summary']['configuration']
    return (arm['summary'].get('scheduler_variant', 'contiguous_fixed_slots'),
            config['backend'], config['pool_size'])


def assemble_pairs(specifications, loader=load_full):
    require(len(specifications) >= 3, 'at least three explicit complete baseline/candidate pairs are required')
    runs, seeds, pairs, loaded, windows = set(), set(), [], {}, []
    signature = workload = None
    for baseline_path, candidate_path, seed in specifications:
        seed = int(seed)
        baseline_path, candidate_path = relative(baseline_path), relative(candidate_path)
        require(baseline_path != candidate_path and not {baseline_path, candidate_path} & runs,
                'performance runs must be unique across all pairs')
        require(seed not in seeds, 'pair seed offsets must be distinct')
        seeds.add(seed)
        runs.update((baseline_path, candidate_path))
        base, candidate = loader(baseline_path), loader(candidate_path)
        require(base['summary']['configuration']['arm'] == 'baseline'
                and candidate['summary']['configuration']['arm'] == 'pool', 'incorrect comparison arm labels')
        require(base['summary']['configuration']['seed_offset'] == candidate['summary']['configuration']['seed_offset'] == seed,
                'explicit pair seed differs from raw configuration')
        require(base['inputs']['paths'] == candidate['inputs']['paths']
                and base['inputs']['weights'] == candidate['inputs']['weights']
                and base['inputs']['generation'] == candidate['inputs']['generation']
                and base['inputs']['plan'] == candidate['inputs']['plan']
                and base['inputs']['manifest_sha256'] == candidate['inputs']['manifest_sha256'],
                'baseline/candidate workload, seeds, weights or generation differ')
        inputs = base['inputs']
        workload_here = dict(weights=inputs['weights'], generation=inputs['generation'],
            manifest_sha256=inputs['manifest_sha256'],
            plan={k: v for k, v in inputs['plan'].items() if k != 'path_seeds'},
            paths=[{k: v for k, v in p.items() if k not in ('seed', 'model_seed', 'simulator_seed')}
                   for p in inputs['paths']])
        require(workload in (None, workload_here), 'input workload differs across seed groups')
        workload = workload_here
        this_signature = candidate_signature(candidate)
        require(signature in (None, this_signature), 'different candidate implementations were mixed across pairs')
        signature = this_signature
        for name, value in ((baseline_path, base), (candidate_path, candidate)):
            loaded[name] = value
            metrics = value['metrics']
            windows.append((metrics['guardian_start'], metrics['guardian_end'], name, seed))
        b, c = base['metrics'], candidate['metrics']
        pairs.append(dict(baseline=baseline_path, candidate=candidate_path, seed_offset=seed,
            baseline_metrics=b, candidate_metrics=c, latency_ratio=c['seconds'] / b['seconds'],
            event_throughput_ratio=c['events_per_second'] / b['events_per_second'],
            event_count_ratio=c['events'] / b['events'], trajectories_have_different_event_counts=c['events'] != b['events']))
    ordered = sorted(windows)
    require(all(a[1] <= b[0] for a, b in zip(ordered, ordered[1:])), 'comparison GPU experiments overlap')
    require(all(ordered[i][3] == ordered[i + 1][3] for i in range(0, len(ordered), 2)),
            'complete baseline/candidate experiments were not interleaved in pairs')
    return pairs, loaded, [w[2] for w in ordered], signature


def check_ic_binding(ic, pairs, loaded):
    require(ic['status'] == 'complete_smoke_evaluation', 'IC/noise evaluation missing or anomalous')
    checked_hashes(ic['evidence_sha256'])
    checked_hashes(ic['method']['sources'])
    require(ic['evaluator_sha256'] == digest(ROOT / 'scripts/evaluate_results.py'), 'IC evaluator has changed')
    require(ic['sample_scope']['stock_days'] == 4 and ic['sample_scope']['path_count_per_stock'] == 16,
            'expected four-security MC16 IC smoke cohort')
    require(all(c['invalid_tokens'] == 0 for c in ic['counters'].values()), 'invalid sampled tokens in IC evidence')
    evidence = {str((ROOT / name).resolve()): value for name, value in ic['evidence_sha256'].items()}
    roles = {'baseline', 'candidate', 'reference_noise'}
    require(type(ic.get('arm_binding_version')) is int and ic['arm_binding_version'] == 1
            and set(ic.get('arm_bindings', {})) == roles,
            'IC report needs explicit versioned baseline/candidate/noise role bindings')

    def identified(role, run):
        arm = loaded[run]['summary']['arms'][0]
        binding = ic['arm_bindings'][role]
        inputs = (ROOT / run / arm['inputs']).resolve()
        result = (ROOT / run / arm['result']).resolve()
        trajectories = result.parent / 'trajectories.json'
        # The result's repeat directory and input directory identify both the
        # measured arm and its repeat; unordered evidence membership cannot do so.
        if not result.parent.name.startswith('repeat-'):
            return False
        repeat = int(result.parent.name.removeprefix('repeat-'))
        if (binding.get('directory') != str(inputs.parent)
                or type(binding.get('repeat')) is not int or binding['repeat'] != repeat):
            return False
        for key, path in (('inputs', inputs), ('result', result), ('trajectories', trajectories)):
            record = binding.get(key, {})
            if (record.get('path') != str(path) or str(path) not in evidence
                    or record.get('sha256') != evidence[str(path)]):
                return False
        return True

    matching = [p for p in pairs if identified('baseline', p['baseline'])
                and identified('candidate', p['candidate'])]
    require(len(matching) == 1, 'IC role bindings must identify one measured baseline/candidate pair')
    pair = matching[0]
    noise = [p for p in pairs if p['seed_offset'] != pair['seed_offset']
             and identified('reference_noise', p['baseline'])]
    require(len(noise) == 1, 'IC report needs one role-bound measured independent-seed baseline noise reference')
    for model, run in (('baseline', pair['baseline']), ('candidate', pair['candidate']),
                       ('reference_noise', noise[0]['baseline'])):
        require(ic['sample_scope']['path_seeds'][model] == loaded[run]['inputs']['plan']['path_seeds'],
                'IC/model seed mapping disagrees with measured runs')
    return dict(baseline=pair['baseline'], candidate=pair['candidate'], noise_reference=noise[0]['baseline'])


def failed_runs():
    failures, refs = [], []
    for path in sorted((ROOT / 'raw').glob('*/guard.jsonl')):
        run = str(path.parent.relative_to(ROOT))
        records = [json.loads(line) for line in path.read_text().splitlines()]
        terminal = [r for r in records if r.get('event') == 'terminal']
        require(len(terminal) == 1, 'unresolved raw experiment: ' + run)
        end = terminal[0]
        if end.get('normal') is True and end.get('clean') is True:
            continue
        messages = []
        stderr = path.parent / 'stderr.log'
        if stderr.is_file():
            messages = [line[:1500] for line in stderr.read_text().splitlines()
                        if line.split(':', 1)[0].endswith('Error')][:4]
            refs.append(str(stderr.relative_to(ROOT)))
        refs.append(str(path.relative_to(ROOT)))
        failures.append(dict(run=run, reason=end.get('reason'), normal=end.get('normal'),
            clean=end.get('clean'), status_codes=end.get('status_codes'),
            canonical_reservation=end.get('reservation'), error_messages=messages))
    return failures, refs


def instrumentation_control(instrumented, repaired):
    old, new = load_full(instrumented, current=False), load_full(repaired, current=False)
    require(old['summary']['configuration']['arm'] == 'instrumented'
            and new['summary']['configuration']['arm'] == 'baseline', 'wrong instrumentation control arms')
    require(old['inputs']['paths'] == new['inputs']['paths'] and old['inputs']['weights'] == new['inputs']['weights']
            and old['inputs']['generation'] == new['inputs']['generation'], 'instrumentation control inputs differ')
    before, after = old['metrics'], new['metrics']
    require(before['events'] == after['events'], 'instrumentation control event counts diverged')
    result = dict(original=before, repaired=after, latency_ratio=after['seconds'] / before['seconds'],
        latency_reduction_fraction=1 - after['seconds'] / before['seconds'],
        same_event_count=before['events'],
        interpretation='Single same-seed instrumentation control, separate from pool optimization; repaired sampling dispatch is the performance comparator.',
        limitation='One control pair and matching counts do not by themselves prove trajectory equivalence or stable speedup.')
    return result, old['files'] + new['files']


def build(specifications, ic_path, instrumented, repaired, correctness, recommend=False, *, validated_pool=None):
    from verify_direct import verify_pool
    # Pool validation includes guarded numerical/lifecycle evidence and full smoke.
    # It remains independent from this report assembler.
    pool = verify_pool() if validated_pool is None else validated_pool
    require(relative(correctness) == pool['correctness_run'], 'correctness run differs from verified pool report')
    pairs, loaded, order, signature = assemble_pairs(specifications)
    proof = read(ROOT / relative(correctness) / 'pool-results.json')
    require(proof.get('backend') == signature[1], 'correctness and measured backend differ')
    if signature[0] == 'masked_fixed_slots':
        require(proof['status'] == 'masked_pool_correctness_passed', 'masked scheduler correctness evidence required')
    ic_path = relative(ic_path)
    ic = read(ROOT / ic_path)
    ic_binding = check_ic_binding(ic, pairs, loaded)
    control, control_files = instrumentation_control(instrumented, repaired)
    failures, failure_files = failed_runs()
    ratios = [p['latency_ratio'] for p in pairs]
    stable = all(r < 1 for r in ratios)
    require(not recommend or stable, 'cannot recommend a candidate without improvement in every measured pair')
    files = set(control_files + failure_files + [ic_path, 'reports/pool.json', 'reports/numerical-contract.json',
                                               'reports/verify_direct.py', 'reports/build_final.py', 'reports/artifact-reconciliation.json',
                                               'reports/reproduce-direct.md', 'reports/direct-cpu-tests.log', 'reports/ic-method.md', 'repro.sh', 'README.md'])
    files.update(str(Path(relative(correctness)) / name) for name in
                 ('pool-results.json', 'guard.jsonl', 'collect-terminal.json', 'observer-terminal.json',
                  'resource-summary.json', 'source-manifest.json', 'source-manifest-after.json',
                  'input-manifest.json', 'input-manifest-after.json'))
    for arm in loaded.values():
        files.update(arm['files'])
    sources = sorted(str(p.relative_to(ROOT)) for directory in ('src', 'scripts', 'tests')
                     for p in (ROOT / directory).glob('*.py'))
    files.update(sources)
    if signature[0] == 'masked_fixed_slots':
        files.update('raw/.masked-build/' + name for name in ('build.json', 'qkv_masked.cu', 'qkv_masked.so'))
    base_seconds = sum(p['baseline_metrics']['seconds'] for p in pairs)
    candidate_seconds = sum(p['candidate_metrics']['seconds'] for p in pairs)
    report = dict(status='complete', mode='direct_execution', completion_scope='Measured evidence assembled; independent final review remains separate.',
        candidate=dict(scheduler_variant=signature[0], backend=signature[1], pool_size=signature[2]),
        correctness_run=relative(correctness), comparisons=pairs, execution_order=order,
        stable_latency_improvement=stable, recommended_changed=bool(recommend),
        recommended_default='measured_pool_candidate' if recommend else 'corrected_sequential_baseline',
        disposition=('Explicit candidate selection supported by all measured latency pairs and completed IC/noise evidence; no broad equivalence claim.'
                     if recommend else 'Baseline retained; candidate measurements and negative results are reported without automatic promotion.'),
        performance=dict(pairs=len(pairs), median_latency_ratio=statistics.median(ratios),
            minimum_latency_ratio=min(ratios), maximum_latency_ratio=max(ratios),
            total_baseline_seconds=base_seconds, total_candidate_seconds=candidate_seconds,
            aggregate_latency_ratio=candidate_seconds / base_seconds,
            total_baseline_events=sum(p['baseline_metrics']['events'] for p in pairs),
            total_candidate_events=sum(p['candidate_metrics']['events'] for p in pairs),
            median_event_throughput_ratio=statistics.median(p['event_throughput_ratio'] for p in pairs)),
        ic_report=ic_path, ic_run_binding=ic_binding, instrumentation_control=control,
        failed_runs=failures, direct_source_sha256={p: digest(ROOT / p) for p in sources},
        evidence_sha256={p: digest(ROOT / p) for p in sorted(files)},
        limitations=['Four prepared securities on one trading day with MC16 full 30-minute forecasts; no market-wide or statistical equivalence claim.',
                     'Three seed groups are bounded evidence, not a universal speedup guarantee; all pair results remain visible.',
                     'The fixed tile cost table is heuristic and seeded from an earlier Triton proxy; native performance is measured directly, not inferred from those estimates.',
                     'Sampled trajectories can diverge: total task latency, event counts and event-normalized throughput are distinct measurements.',
                     'The startup_seconds field records independent driver warmup only, not full cold start. Model/input loading and disk serialization are outside it and included in guardian elapsed time; task timing uses synchronized endpoints.',
                     'Host timing buckets overlap simulator/state work and include waits; they are not additive GPU kernel timings.',
                     'NVML maxima are discrete process-memory samples; allocator maxima are reported separately.',
                     'Tail step counts and per-security completion times are available; no independently isolated tail wall-time measurement is claimed.',
                     'The IC report is descriptive and includes independent-seed reference noise; no new business tolerance or noninferiority conclusion is inferred.',
                     'Failed runs retain original errors, raw files and full canonical charges; excluded variants are not averaged into the selected candidate.',
                     'Seed0 runs and the original-instrumentation control precede expanded compiled-artifact manifests. Frozen attention and simulator binaries were independently reconciled; missing historical before/after bindings were not reconstructed. Later pairs and numerical proof explicitly seal the202 precompiled artifacts in both manifests.'])
    return report


def markdown(report):
    lines = ['# OTTER direct-execution results', '', report['disposition'], '',
             f"Candidate: {report['candidate']['scheduler_variant']}, {report['candidate']['backend']}, "
             f"pool capacity {report['candidate']['pool_size']}. Each arm completes the same four-security MC16, 30-minute workload.", '',
             '| Seed offset | Baseline seconds | Candidate seconds | Latency ratio | Baseline events | Candidate events | Throughput ratio |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for pair in report['comparisons']:
        b, c = pair['baseline_metrics'], pair['candidate_metrics']
        lines.append(f"| {pair['seed_offset']} | {b['seconds']:.3f} | {c['seconds']:.3f} | {pair['latency_ratio']:.4f} | "
                     f"{b['events']} | {c['events']} | {pair['event_throughput_ratio']:.4f} |")
    control = report['instrumentation_control']
    lines += ['', f"Instrumentation control: original wrapper {control['original']['seconds']:.3f} seconds; "
              f"corrected dispatch {control['repaired']['seconds']:.3f} seconds, both {control['same_event_count']} events. "
              'This single control is separate from pool gains. All pool comparisons use the corrected baseline.', '',
              '## Memory, independent warmup and tail', '',
              '| Run | Independent warmup seconds | Allocator max GiB | Sampled process max MiB | Frozen B1 tail steps |',
              '| --- | ---: | ---: | ---: | ---: |']
    for pair in report['comparisons']:
        for arm in (pair['baseline_metrics'], pair['candidate_metrics']):
            lines.append(f"| {arm['run']} | {arm['startup_seconds']:.3f} | "
                         f"{arm['allocator']['max_allocated_bytes'] / 2**30:.3f} | {arm['sampled_peak_process_mib']} | "
                         f"{arm['tail']['single_remaining_frozen_a_steps']} |")
    lines += ['', 'Per-security latency, actual batch sizes, slot-copy counters and raw timing buckets are in `final.json`.', '',
              '## IC, failures and scope', '',
              f"Original-definition IC/RankIC and independent-seed noise results: [{report['ic_report']}]({ROOT / report['ic_report']}). "
              'The report preserves archived labels, missingness, event rejection counts and return distributions.', '',
              f"{len(report['failed_runs'])} failed guarded experiments are retained and indexed in `final.json`; none is relabeled as successful.", '',
              *['- ' + item for item in report['limitations']], '',
              'Independent final review is a separate completion condition; assembling this report does not fabricate its approval.', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pair', nargs=3, action='append', required=True,
                        metavar=('BASELINE_RUN', 'CANDIDATE_RUN', 'SEED_OFFSET'))
    parser.add_argument('--ic-report', required=True)
    parser.add_argument('--correctness-run', required=True)
    parser.add_argument('--instrumented-control', default='raw/direct-instrumented-s0')
    parser.add_argument('--repaired-control', default='raw/direct-baseline-s0')
    parser.add_argument('--recommend-candidate', action='store_true')
    parser.add_argument('--output-json', default='reports/final.json')
    parser.add_argument('--output-md', default='reports/final.md')
    args = parser.parse_args()
    require(len(args.pair) >= 3, 'at least three explicit pairs are required; no incomplete report will be generated')
    report = build(args.pair, args.ic_report, args.instrumented_control, args.repaired_control,
                   args.correctness_run, args.recommend_candidate)
    output_json, output_md = [ROOT / relative(name) for name in (args.output_json, args.output_md)]
    require(output_json != output_md and all(p.parent == ROOT / 'reports' for p in (output_json, output_md)),
            'final output must be two distinct files directly inside reports/')
    require(all(str(p.relative_to(ROOT)) not in report['evidence_sha256'] for p in (output_json, output_md)),
            'output must not overwrite input evidence')
    output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    output_md.write_text(markdown(report))
    print(json.dumps(dict(status=report['status'], pairs=len(report['comparisons']),
                         stable_latency_improvement=report['stable_latency_improvement'],
                         recommended_changed=report['recommended_changed'], output=str(output_json))))


if __name__ == '__main__':
    main()
