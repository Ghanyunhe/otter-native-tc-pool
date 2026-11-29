"""Build a pool report only from completed, independently checked raw evidence."""
import argparse
import hashlib
import json
from pathlib import Path

from verify_direct import verify_correctness, full_run, require, artifact_coverage

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def evidence_files(relative, summary=None):
    run = ROOT/relative
    names = ['guard.jsonl', 'collect-terminal.json', 'observer-terminal.json',
             'resource-summary.json', 'source-manifest.json', 'source-manifest-after.json',
             'input-manifest.json', 'input-manifest-after.json', 'cuda-device.json',
             'stdout.log', 'stderr.log']
    if summary is None:
        names.append('pool-results.json')
    else:
        names.append('full-results.json')
        arm = summary['arms'][0]
        names += [arm['result'], arm['inputs'], arm['arm']+'/warmup.json',
                  arm['arm']+'/dispatches.json', arm['arm']+'/repeat-1/trajectories.json',
                  arm['arm']+'/repeat-1/final-arrays.pt', arm['arm']+'/repeat-1/scheduling.jsonl']
        if arm['arm'] == 'pool':
            names.append('pool/repeat-1/pool-cleanup.json')
    require(all((run/name).is_file() for name in names), 'missing complete raw evidence in '+relative)
    return [str(Path(relative)/name) for name in names]


def failed_runs():
    """Retain completed failed masked attempts; never classify an active run."""
    failures, refs = [], []
    for run in sorted((ROOT/'raw').glob('masked-*')):
        collector, guard = run/'collect-terminal.json', run/'guard.jsonl'
        if not collector.is_file() or not guard.is_file():
            continue
        terminal = [json.loads(line) for line in guard.read_text().splitlines()
                    if json.loads(line).get('event') == 'terminal']
        if len(terminal) != 1:
            continue
        record = json.loads(collector.read_text())
        if record['returncode'] == 0 and terminal[0]['normal'] and terminal[0]['clean']:
            continue
        relative = str(run.relative_to(ROOT))
        failures.append(dict(run=relative, returncode=record['returncode'],
            guardian_normal=terminal[0]['normal'], guardian_clean=terminal[0]['clean'],
            reason='Failed attempt retained; exact error and partial evidence are in its stderr/progress files.'))
        for name in ('guard.jsonl', 'collect-terminal.json', 'observer-terminal.json',
                     'resource-summary.json', 'source-manifest.json', 'source-manifest-after.json',
                     'input-manifest.json', 'input-manifest-after.json', 'stderr.log',
                     'pool-progress.json', 'masked-progress.json', 'pool-failure.json'):
            if (run/name).is_file():
                refs.append(str(Path(relative)/name))
    return failures, refs


def build(correctness, baseline, candidate):
    # Checks precede all report writes. Missing or failed full-task evidence must
    # leave the previous incomplete report intact, never create a success draft.
    proof, checked = verify_correctness(correctness)
    base_summary, base_record, base_inputs = full_run(baseline)
    pool_summary, pool_record, pool_inputs = full_run(candidate)
    base, pool = base_summary['arms'][0], pool_summary['arms'][0]
    require(base['arm'] == 'baseline' and pool['arm'] == 'pool', 'expected baseline/pool full arms')
    require(base_inputs['paths'] == pool_inputs['paths'] and base_inputs['weights'] == pool_inputs['weights'],
            'baseline/pool workload, seeds or weights differ')
    require(pool_summary['configuration']['backend'] == proof['backend']
            and (pool_summary.get('scheduler_variant') == 'masked_fixed_slots') == checked['masked'],
            'full-task candidate/backend differs from successful numerical screen')
    rows = [r for case in proof['teacher_forcing'] for r in case['rows']]
    if checked['masked']:
        rows += proof['masked_changing_masks']['rows']
    refs = ['src/fixed_pool.py', 'src/pool_timing.py', 'src/dispatch_instrumentation.py',
            'scripts/pool_full_task.py', 'scripts/launch_direct.py', 'scripts/payload_direct.py',
            'src/tensorcore_kernels.py', 'src/tensorcore_linear.py',
            'tests/test_fixed_pool.py', 'tests/test_pool_driver.py', 'reports/numerical-contract.json',
            'reports/verify_direct.py', 'reports/build_pool.py']
    if checked['masked']:
        refs += ['src/masked_pool.py', 'scripts/masked_pool_probe.py', 'scripts/launch_masked.py',
                 'scripts/payload_masked.py', 'scripts/build_masked_qkv.py', 'tests/test_masked_pool.py',
                 'raw/.masked-build/qkv_masked.cu', 'raw/.masked-build/qkv_masked.so',
                 'raw/.masked-build/build.json']
    else:
        refs.append('scripts/fixed_pool_probe.py')
    refs += evidence_files(correctness)
    refs += evidence_files(baseline, base_summary)
    refs += evidence_files(candidate, pool_summary)
    failures, failure_refs = failed_runs()
    refs += failure_refs
    artifact_provenance = {run: artifact_coverage(run) for run in (correctness, baseline, candidate)}
    refs.append('scripts/bind_artifacts.py')
    if any(row['mode'] == 'historical_reconciliation' for row in artifact_provenance.values()):
        refs.append('reports/artifact-reconciliation.json')
    limitations = [
        'One pool/baseline pair is screening, not proof of stable end-to-end gain.',
        'Four prepared securities on one trading day; no market-wide equivalence claim.',
        'Attention and output head retain original arithmetic in chunks of at most16.',
        'Allocation/admission/refresh/capture restoration and final B1 detach still copy cache bytes.',
        'No asynchronous CPU queue added. Capacity boundary is a controlled synthetic state.',
        'NVML resource peaks are sampled; allocator peaks are separately reported.']
    if any(row['mode'] == 'historical_reconciliation' for row in artifact_provenance.values()):
        limitations.append('Named historical runs omitted some compiled artifacts/metadata from their launch manifests. Frozen attention and simulator binaries are independently reconciled; this does not reconstruct original before/after bindings. See artifact_provenance for the current inventory not sealed historically.')
    if checked['masked']:
        limitations += [
            'Masked tiles execute inactive scratch arithmetic; persistent inactive KV, gap and positions must remain bitwise unchanged.',
            'Physical row steps include padding work; logical row steps count only active paths. Padding is not useful throughput.',
            'Scheduling prices for small tiles are estimates; pool64 performance requires actual complete-task measurement.']
        if any(x['run'] == 'raw/masked-pool-correctness-v1' for x in failures):
            limitations.append('The earlier Triton masked screen failed the frozen maximum-absolute-error gate; its failed evidence remains archived. No tolerance was relaxed.')
    else:
        limitations.append('Contiguous active blocks avoid live KV relocation; occupancy holes reduce batch utilization.')
    report = dict(status='complete', mode='direct_execution', correctness_run=correctness,
        scheduler_variant='masked_fixed_slots' if checked['masked'] else 'fixed_slots',
        backend=proof['backend'], baseline_full_run=baseline, pool_full_run=candidate,
        teacher_steps=len(rows), max_abs=max(r['max_abs'] for r in rows),
        worst_nrmse=max(r['nrmse'] for r in rows), min_cosine=min(r['cosine'] for r in rows),
        lifecycle=proof['lifecycle'], sampling=proof['sampling'],
        masked_changing_masks=(dict(steps=proof['masked_changing_masks']['steps'],
            mask_changes=proof['masked_changing_masks']['mask_changes'],
            all_inactive_bitwise_equal=all(r['inactive_bitwise_equal'] for r in proof['masked_changing_masks']['rows']),
            all_positions_equal=all(r['positions_equal'] for r in proof['masked_changing_masks']['rows']),
            all_scratch_finite=all(r['scratch_finite'] for r in proof['masked_changing_masks']['rows']))
            if checked['masked'] else None),
        full_task=dict(baseline=base, pool=pool, latency_ratio=pool['seconds']/base['seconds'],
                       throughput_ratio=pool['events_per_second']/base['events_per_second'],
                       pool_statistics=pool_record['pool_statistics']),
        failed_experiments=failures, recommended_default=False,
        artifact_provenance=artifact_provenance,
        disposition='Opt-in pool; final recommendation requires repeated latency and IC/noise evaluation.',
        performance_negative_skip=False, limitations=limitations,
        evidence_sha256={p: digest(ROOT/p) for p in sorted(set(refs))})
    require(report['teacher_steps'] == checked['teacher_steps'], 'report teacher count mismatch')
    variant = ('Masked fixed-slot tiles retain each path KV address, executing inactive scratch rows without changing their persistent state.'
               if checked['masked'] else
               'Stable contiguous rows are borrowed by CUDA Graph tiles; occupancy holes split execution without relocating surviving KV.')
    text = ('# Fixed-slot pool evidence\n\n' + variant +
        ' Retired sessions and stale generations are rejected.\n\n' +
        f"The guarded {proof['backend']} screen passed {len(rows)} teacher steps over B1/B16/B32/B64 and mixed short/long contexts. " +
        f"Maximum absolute logit difference {report['max_abs']:.6g}; worst NRMSE {report['worst_nrmse']:.6g}. " +
        f"All {len(proof['lifecycle']['checks'])} lifecycle checks passed. " +
        ('The additional 256 changing-mask steps check every inactive tensor, position and scratch output; global singleton detach is compared with an independent reference. '
         if checked['masked'] else '') +
        'Sampling uses three independent CUDA streams and path generators.\n\n' +
        f"Full64-path, 30-minute workload: corrected baseline {base['seconds']:.3f}s / {base['events']} events; " +
        f"pool {pool['seconds']:.3f}s / {pool['events']} events. " +
        f"Latency ratio {report['full_task']['latency_ratio']:.4f}; event-throughput ratio {report['full_task']['throughput_ratio']:.4f}. " +
        'Startup is reported separately; lazy captures remain inside complete-task timing. This single pair does not establish stable speedup.\n\n' +
        'The candidate remains opt-in pending repeated measurement and original IC/RankIC evaluation.\n\n' +
        '\n'.join('- '+item for item in limitations) + '\n\n' +
        'See pool.json for complete raw hashes, failed attempts, numerical extrema and physical/logical/padding counters.\n')
    (ROOT/'reports/pool.json').write_text(json.dumps(report, indent=2)+'\n')
    (ROOT/'reports/pool.md').write_text(text)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--correctness', default='raw/masked-pool-native-correctness-v2')
    parser.add_argument('--baseline', default='raw/direct-baseline-s0')
    parser.add_argument('--candidate', default='raw/masked-native64-s0')
    args = parser.parse_args()
    result = build(args.correctness, args.baseline, args.candidate)
    print(json.dumps(dict(status=result['status'], latency_ratio=result['full_task']['latency_ratio'])))
