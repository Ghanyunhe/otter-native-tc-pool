"""Read-only evidence checks for direct execution, independent of workflow state."""
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'reports'), str(ROOT/'scripts')]


def read(relative):
    return json.loads((ROOT/relative).read_text())


def require(value, message):
    if not value:
        raise ValueError(message)


def hashes(mapping):
    require(bool(mapping), 'missing evidence hashes')
    for name, expected in mapping.items():
        with (ROOT/name).open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        require(actual == expected, 'evidence changed: '+name)


def numerical(row, limits):
    require(row.get('finite') is True and all(type(row.get(k)) in (int, float)
            and math.isfinite(row[k]) for k in ('max_abs', 'nrmse', 'cosine')),
            'nonfinite or missing numerical evidence')
    require(0 <= row['max_abs'] <= limits['max_abs'] and 0 <= row['nrmse'] <= limits['nrmse']
            and limits['min_cosine'] <= row['cosine'] <= 1.000001, 'numerical gate failed')


def cache_nrmse(value, limits):
    require(type(value) in (int, float) and math.isfinite(value)
            and 0 <= value <= limits['nrmse'], 'active cache numerical gate failed')


def graph_records(graphs, *, masked=False, binary=None):
    require(bool(graphs), 'missing executed graphs')
    for graph in graphs:
        require(graph.get('capture_preserved') is True and type(graph['replays']) is int
                and graph['replays'] > 0 and graph['batch'] in (1, 2, 4, 8, 16, 32, 64),
                'graph execution/capture preservation missing')
        if masked:
            require(graph['capture_restore_bytes'] > 0 and isinstance(graph.get('qkv_binary_sha256'), str),
                    'masked graph build/capture proof missing')
            if binary is not None:
                require(graph['qkv_binary_sha256'] == binary, 'graph used a different masked QKV binary')


def pool_statistics(stat, *, masked, logical, replays=None, graphs=None):
    require(stat['membership_relocation_bytes'] == 0 and stat['poisoned'] is False
            and stat['asynchronous_cpu_work'] is False, 'pool relocation, execution failure or unknown async path')
    require(type(stat['captures']) is int and stat['captures'] > 0, 'no pool graph captures')
    if masked:
        for name in ('physical_row_steps', 'padding_compute_row_steps', 'padding_cache_writes',
                     'masked_graph_replays', 'padding_rows_executed'):
            require(type(stat.get(name)) is int and stat[name] >= 0, 'invalid masked counter: '+name)
        require(stat['physical_row_steps'] == logical + stat['padding_compute_row_steps']
                and stat['padding_cache_writes'] == 0
                and stat['padding_rows_executed'] == stat['padding_compute_row_steps'],
                'masked logical/physical/padding accounting mismatch')
        require(stat['masked_graph_replays'] > 0 and bool(stat.get('padding_semantics')),
                'masked execution semantics missing')
        if replays is not None:
            require(stat['masked_graph_replays'] == replays, 'masked replay count mismatch')
    else:
        require(stat['padding_rows_executed'] == 0, 'unmasked pool executed padding')
    if graphs is not None:
        graph_records(graphs, masked=masked)
        require(stat['captures'] == len(graphs), 'capture inventory mismatch')
        if masked:
            require(stat['capture_restore_bytes'] == sum(g['capture_restore_bytes'] for g in graphs)
                    and stat['physical_row_steps'] == sum(g['batch']*g['replays'] for g in graphs)
                    and stat['masked_graph_replays'] == sum(g['replays'] for g in graphs),
                    'masked counters disagree with executed graphs')


def guarded_run(relative, sources, *, current=True, archived_sources=()):
    from verify_delivery import verify_guarded_candidate_run
    run = verify_guarded_candidate_run(relative, sources if current else set())
    manifest = json.loads((run/'source-manifest.json').read_text())
    require(all(str(ROOT/name) in manifest for name in set(sources) | set(archived_sources)),
            'executed source missing from manifest')
    helper = ROOT/'scripts/bind_artifacts.py'
    if current and str(helper) in manifest:
        require(hashlib.sha256(helper.read_bytes()).hexdigest() == manifest[str(helper)],
                'executed artifact-binding helper changed')
    return run


def artifact_coverage(relative):
    """Distinguish per-run sealing from an explicit, limited historical reconciliation."""
    from bind_artifacts import artifact_paths
    run = ROOT/relative
    manifests = [json.loads((run/(kind+'-manifest.json')).read_text()) for kind in ('source','input')]
    paths = artifact_paths()
    missing = [str(path) for path in paths if any(str(path) not in m for m in manifests)]
    if not missing:
        for path in paths:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            require(all(m[str(path)] == digest for m in manifests), 'sealed artifact mismatch: '+str(path))
        return dict(mode='sealed_before_after', artifact_count=len(paths), unsealed_artifacts=[])
    reconciliation = read('reports/artifact-reconciliation.json')
    require(reconciliation['status'] == 'reconciled' and relative in reconciliation['reconciled_runs']
            and reconciliation.get('limitations'), 'unsealed run lacks explicit historical reconciliation')
    hashes(reconciliation['artifact_sha256'])
    hashes(reconciliation['evidence_sha256'])
    frozen = ROOT.parent/'native_batch_continuous_20261128'
    originals = [frozen/'final-source-manifest.json', frozen/'raw/multi-sequential-r1/source-manifest.json',
                 frozen/'raw/multi-sequential-r1/source-manifest-after.json']
    require(all(str(p) in reconciliation['evidence_sha256'] for p in originals),
            'historical reconciliation lacks frozen and complete-run references')
    prior = [json.loads(p.read_text()) for p in originals]
    attention = [frozen/'build'/folder/name for folder in ('kernels16','strategy3')
                 for name in ('forward.cubin','combine.cubin','build.json')]
    for path in attention:
        digest = reconciliation['artifact_sha256'].get(str(path))
        require(digest and all(m.get(str(path), m.get(str(path.relative_to(frozen)))) == digest for m in prior),
                'attention reconciliation disagrees with historical evidence: '+str(path))
    simulator = ROOT.parent/'ic_eval_20261126/fast_A_source/lib/otter-native-simulator.so'
    adapter = ROOT.parent/'native_batch_20261127/raw/api-continuation/v4-adapter/source-manifest.json'
    inputs = frozen/'raw/multi-sequential-r1/worker/inputs.json'
    require(all(str(p) in reconciliation['evidence_sha256'] for p in (adapter, inputs)),
            'simulator reconciliation lacks independent historical references')
    digest = reconciliation['artifact_sha256'].get(str(simulator))
    require(digest and json.loads(adapter.read_text())['files'].get(str(simulator)) == digest
            and json.loads(inputs.read_text())['manifest']['simulator_library_sha256'] == digest,
            'simulator reconciliation disagrees with historical evidence')
    return dict(mode='historical_reconciliation', artifact_count=len(paths),
                reconciled_artifacts=sorted(reconciliation['artifact_sha256']), unsealed_artifacts=missing,
                limitations=reconciliation['limitations'],
                warning='Explicit reconciliation is not original per-run sealing; other historical omissions remain disclosed.')


def masked_build(run, graphs=(), summary_record=None):
    directory = ROOT/'raw/.masked-build'
    record = json.loads((directory/'build.json').read_text())
    require(record['status'] == 'compiled' and record['returncode'] == 0
            and record['gpu_execution'] is False, 'masked build did not succeed')
    refs = {'raw/.masked-build/qkv_masked.cu': record['generated_sha256'],
            'raw/.masked-build/qkv_masked.so': record['binary_sha256']}
    hashes(refs)
    require(Path(record['binary']) == directory/'qkv_masked.so'
            and Path(record['generated_source']) == directory/'qkv_masked.cu', 'masked build path mismatch')
    required = set(refs) | {'raw/.masked-build/build.json'}
    for kind in ('source', 'input'):
        manifest = json.loads((run/(kind+'-manifest.json')).read_text())
        require(all(str(ROOT/name) in manifest for name in required), 'masked binary/build absent from '+kind+' manifest')
    sources = json.loads((run/'source-manifest.json').read_text())
    for name, key in (('frozen_source', 'frozen_sha256'), ('frozen_build_source', 'frozen_build_sha256')):
        path = Path(record[name])
        require(sources.get(str(path)) == record[key]
                and hashlib.sha256(path.read_bytes()).hexdigest() == record[key], 'frozen build dependency changed')
    if summary_record is not None:
        require(summary_record == record, 'masked summary build receipt mismatch')
    if graphs:
        graph_records(graphs, masked=True, binary=record['binary_sha256'])
    return record


def full_run(relative, *, current=True):
    summary = read(str(Path(relative)/'full-results.json'))
    config = summary['configuration']
    masked = summary.get('scheduler_variant') == 'masked_fixed_slots'
    require(summary.get('scheduler_variant') in (None, 'fixed_slots', 'masked_fixed_slots'), 'unknown scheduler variant')
    require(not masked or config['arm'] == 'pool', 'masked variant on a non-pool arm')
    sources = {'scripts/pool_full_task.py'}
    sources.add('scripts/payload_masked.py' if masked else 'scripts/payload_direct.py')
    archived = {'scripts/launch_masked.py' if masked else 'scripts/launch_direct.py'}
    if config['arm'] == 'pool':
        sources.update({'src/fixed_pool.py','src/pool_timing.py','src/dispatch_instrumentation.py',
                        'src/tensorcore_kernels.py','src/tensorcore_linear.py'})
    elif config['arm'] == 'baseline':
        sources.update({'src/timing_multi.py','src/dispatch_instrumentation.py'})
    if masked:
        sources.add('src/masked_pool.py')
    run = guarded_run(relative, sources, current=current, archived_sources=archived)
    artifact_coverage(relative)
    require(summary['status'] == 'single_arm_full_horizon_complete' and len(summary['arms']) == 1,
            'incomplete direct arm')
    arm = summary['arms'][0]
    require(arm['arm'] == config['arm'], 'arm/configuration mismatch')
    record = json.loads((run/arm['result']).read_text())
    inputs = json.loads((run/arm['inputs']).read_text())
    from pool_full_task import validate_result
    validate_result(record, inputs, arm['path_seeds'])
    require(arm['seconds'] == record['seconds'] and arm['events'] == record['events']
            and arm['events_per_second'] == record['events']/record['seconds'], 'arm summary mismatch')
    if arm['arm'] == 'pool':
        stat = record['pool_statistics']
        pool_statistics(stat, masked=masked, logical=record['native_logical_row_steps'],
                        replays=record['graph_replays'], graphs=record['graph_records'])
        require(stat['slot_admissions'] >= 64,
                'pool did not execute all paths cleanly')
        require(record['backend'] == config['backend'] and record['pool_size'] == config['pool_size']
                and record['lazy_pool_capture_included'] is True, 'pool backend/capture scope mismatch')
        batches = record['actual_native_replay_batches']
        require(all(int(k) in (1,2,4,8,16,32,64) and type(v) is int and v > 0 for k,v in batches.items()),
                'invalid actual replay batch inventory')
        physical = sum(int(k)*v for k,v in batches.items())
        require(sum(batches.values()) == record['graph_replays'], 'batch replay counts disagree')
        if masked:
            require(physical == stat['physical_row_steps'], 'physical row count disagrees with batch inventory')
            require(isinstance(summary.get('masked_qkv_build'), dict), 'masked full run omitted build receipt')
            masked_build(run, record['graph_records'], summary.get('masked_qkv_build'))
            dispatches = json.loads((run/'pool/dispatches.json').read_text())
            actual = {row['batch']: row['count'] for row in dispatches if row['kernel'] == 'masked_qkv'}
            require(set(actual) == {g['batch'] for g in record['graph_records']}
                    and all(type(n) is int and n > 0 for n in actual.values()),
                    'masked QKV dispatch not observed for captured batch sizes')
        else:
            require(physical == record['native_logical_row_steps'], 'unmasked physical/logical mismatch')
        cleanup = json.loads((run/'pool/repeat-1/pool-cleanup.json').read_text())
        require(cleanup['bound_empty'] and cleanup['statistics']['active_slots'] == 0,
                'pool retained live slot bindings')
        require(cleanup['statistics']['slot_admissions'] == cleanup['statistics']['slot_releases']
                and cleanup['statistics']['poisoned'] is False, 'pool did not release every admission')
    return summary, record, inputs


def changing_mask_proof(case, limits, layers):
    require(case['steps'] == 256 and case['batch'] == 16 and case['contexts'] == [128,4096]*8,
            'changing-mask context/step coverage incomplete')
    rows = case['rows']
    require(len(rows) == 256 and [r['step'] for r in rows] == list(range(256)),
            'missing changing-mask teacher steps')
    counts, previous, changes = [0]*16, None, 0
    for row in rows:
        numerical(row, limits)
        bits = row['active_bits']
        require(type(bits) is int and 0 < bits < 65535, 'missing sparse active mask')
        active = [i for i in range(16) if bits & (1 << i)]
        inactive = [i for i in range(16) if i not in active]
        require(row['active_rows'] == active and row['inactive_rows'] == inactive,
                'mask and active/inactive inventory disagree')
        require(row['inactive_tensor_count'] == layers*5+2
                and row['inactive_bitwise_equal'] is True and row['positions_equal'] is True
                and row['scratch_finite'] is True, 'masked scratch or persistent isolation failed')
        for i in active:
            counts[i] += 1
        changes += int(previous is not None and previous != bits)
        previous = bits
    require(changes == case['mask_changes'] == 255 and len({r['active_bits'] for r in rows}) >= 8,
            'changing-mask diversity missing')
    require(len(case['caches']) == 16 and {c['path'] for c in case['caches']} == set(range(16)),
            'changing-mask final cache inventory incomplete')
    for cache in case['caches']:
        i = cache['path']
        require(cache['active_steps'] == counts[i] and cache['length'] == case['contexts'][i]+counts[i]
                and cache['untouched_prefix_tail'] is True, 'masked path advance/prefix/tail mismatch')
        cache_nrmse(cache['worst_nrmse'], limits)
    require(set(case['checks']) == {'negative_token','empty_mask','nonbinary_mask'}
            and all(v is True for v in case['checks'].values()), 'masked invalid-input protection missing')
    graph_records([case['graph']], masked=True)
    require(case['graph']['batch'] == 16 and case['graph']['replays'] == 256, 'changing-mask replay missing')


def correctness_proof(data, limits):
    masked = data.get('candidate') == 'masked_fixed_slots'
    require(data['status'] == ('masked_pool_correctness_passed' if masked else 'pool_correctness_passed'),
            'pool numerical screen missing')
    require(data['backend'] in ('native','triton'), 'unknown validated pool backend')
    cases = data['teacher_forcing']
    require([(c['batch'], c['contexts']) for c in cases] ==
            [(1,[128]),(1,[4096]),(16,[128,4096]*8),(32,[128,4096]*16),(64,[128,4096]*32)],
            'pool batch/context coverage incomplete')
    for case in cases:
        require(case['steps'] == 256 and len(case['rows']) == 256
                and [r['step'] for r in case['rows']] == list(range(256)), 'teacher steps missing')
        for row in case['rows']:
            numerical(row, limits)
        require(len(case['caches']) == case['batch']
                and {c['path'] for c in case['caches']} == set(range(case['batch'])),
                'missing per-slot cache checks')
        for cache in case['caches']:
            require(cache['untouched_prefix_tail'] is True and cache['positions_equal'] is True
                    and cache['context'] == case['contexts'][cache['path']]
                    and cache['length'] == cache['context']+256, 'cache evidence failed')
            cache_nrmse(cache['worst_nrmse'], limits)
        pool_statistics(case['statistics'], masked=masked, logical=case['batch']*256,
                        replays=sum(g['replays'] for g in case['graphs']), graphs=case['graphs'])
    required = {'inactive_and_free_unchanged','survivor_addresses_stable','departed_handle_rejected',
                'nonready_survivor_after_refresh_and_join','generation_refresh','released_slot_reused',
                'independent_rng_no_scheduler_draws','zero_membership_relocation','invalid_token_no_mutation',
                'stale_retired_session_rejected','active_logits_and_cache_after_transitions',
                'real_prefill_does_not_reuse_bound_session',
                'wrong_stream_rejected','release_empty','capacity_rejected_without_mutation'}
    if masked:
        required |= {'global_singleton_detached','singleton_logits_cache_reference'}
    require(set(data['lifecycle']['checks']) == required
            and all(v is True for v in data['lifecycle']['checks'].values()), 'missing lifecycle proof')
    transitions = data['lifecycle']['transitions']
    expected = {('initial',i,1) for i in range(4)} | {('holes_and_release',i,1) for i in (2,3)}
    expected |= {('refresh_reuse_captured_tile',2,2),('refresh_reuse_captured_tile',3,1),
                 ('refresh_reuse_captured_tile',4,1)}
    if masked:
        expected.add(('global_singleton_detach',0,1))
    require(len(transitions) == len(expected)
            and {(r['transition'],r['path'],r['generation']) for r in transitions} == expected,
            'missing active transition checks')
    for row in transitions:
        numerical(row, limits)
        cache_nrmse(row['worst_cache_nrmse'], limits)
    require(len(data['lifecycle']['capacity_steps']) == 2, 'capacity final steps missing')
    for row in data['lifecycle']['capacity_steps']:
        numerical(row, limits)
    pool_statistics(data['lifecycle']['statistics'], masked=masked, logical=9, replays=3)
    if masked:
        require(data['lifecycle']['statistics']['tail_detach_bytes'] > 0
                and data['lifecycle']['statistics']['active_slots'] == 0,
                'global singleton detach accounting missing')
        changing_mask_proof(data['masked_changing_masks'], limits,
                            data['model_identity']['config']['n_layers'])
    sampling = data['sampling']
    require(sampling['paths'] == 3 and sampling['steps'] == 32 and sampling['actual_cuda_streams'] is True
            and set(sampling['checks']) == {'reordered_tokens','reordered_rng','unaffected_tokens',
                'unaffected_rng','disturbed_rng_changes','graph_per_stream','masks'}
            and all(v is True for v in sampling['checks'].values()), 'sampling independence failed')
    require(len(set(sampling['seeds'])) == 3 and len(sampling['tokens']) == 3
            and all(len(row) == 32 and all(type(t) is int and 0 <= t < 49152 for t in row)
                    for row in sampling['tokens']), 'sampling output coverage missing')
    return dict(masked=masked, teacher_steps=1536 if masked else 1280)


def verify_correctness(relative):
    data = read(str(Path(relative)/'pool-results.json'))
    masked = data.get('candidate') == 'masked_fixed_slots'
    sources = {'src/fixed_pool.py','src/pool_timing.py','src/tensorcore_linear.py',
               'src/tensorcore_kernels.py','scripts/diagnostic_checks.py'}
    sources.update({'src/masked_pool.py','scripts/masked_pool_probe.py',
                    'scripts/payload_masked.py'} if masked
                   else {'scripts/fixed_pool_probe.py','scripts/payload_direct.py'})
    run = guarded_run(relative, sources,
                      archived_sources={'scripts/launch_masked.py' if masked else 'scripts/launch_direct.py'})
    artifact_coverage(relative)
    proof = correctness_proof(data, read('reports/numerical-contract.json')['logits'])
    if masked:
        graphs = [g for c in data['teacher_forcing'] for g in c['graphs']]
        graphs.append(data['masked_changing_masks']['graph'])
        masked_build(run, graphs)
    return data, proof


def verify_pool():
    report = read('reports/pool.json')
    require(report.get('status') == 'complete', 'pool evidence incomplete')
    hashes(report['evidence_sha256'])
    data, proof = verify_correctness(report['correctness_run'])
    baseline, _, base_inputs = full_run(report['baseline_full_run'])
    candidate, _, candidate_inputs = full_run(report['pool_full_run'])
    require(baseline['configuration']['arm'] == 'baseline' and candidate['configuration']['arm'] == 'pool',
            'pool smoke lacks actual baseline/pool comparison')
    require(base_inputs['paths'] == candidate_inputs['paths'] and base_inputs['weights'] == candidate_inputs['weights'],
            'pool comparison input/seed/weight mismatch')
    require(candidate['configuration']['backend'] == data['backend']
            and (candidate.get('scheduler_variant') == 'masked_fixed_slots') == proof['masked'],
            'full task used a different candidate from correctness screen')
    require(report['teacher_steps'] == proof['teacher_steps']
            and report.get('limitations') and type(report['recommended_default']) is bool, 'missing pool disposition')
    require(report['recommended_default'] is False, 'single smoke comparison cannot establish recommendation')
    print(f"pool verified: {proof['teacher_steps']} teacher steps, lifecycle/RNG isolation and full64-path smoke")
    return report


def verify_final(pool_report=None):
    from build_final import build
    report = read('reports/final.json')
    require(report.get('status') == 'complete', 'final direct evidence incomplete')
    hashes(report['evidence_sha256'])
    if pool_report is None:
        pool_report = verify_pool()
    # Rebuild every reported metric and binding from guarded evidence through the
    # same assembly rules. Passing the validated pool avoids recursive or
    # duplicate pool verification. Neither path writes reports.
    control = report['instrumentation_control']
    expected = build(
        [(p['baseline'], p['candidate'], p['seed_offset']) for p in report['comparisons']],
        report['ic_report'], control['original']['run'], control['repaired']['run'],
        report['correctness_run'], report['recommended_changed'], validated_pool=pool_report)
    require(set(report) == set(expected), 'final report fields differ from current evidence schema')
    for field, value in expected.items():
        require(report[field] == value, 'final report differs from recomputed evidence: ' + field)
    from audit_ledger import LEDGER, reconcile
    require(all(not r['error'] and r['ledger_status'] != 'reserved' for r in reconcile(json.loads(LEDGER.read_text()))),
            'unresolved canonical accounting')
    print('direct delivery verified: complete repeated comparisons and original IC/RankIC with seed noise')


if __name__ == '__main__':
    pool = verify_pool()
    if '--all' in sys.argv:
        verify_final(pool)
