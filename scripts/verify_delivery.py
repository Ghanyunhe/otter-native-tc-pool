#!/usr/bin/env python3
"""Read-only delivery checks. Unimplemented later stages fail closed."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]


def verify_diagnosis():
    report = json.loads((ROOT / 'reports/diagnosis.json').read_text())
    run = ROOT / report['successful_run']
    for name, digest in report['evidence_sha256'].items():
        path = (ROOT / name).resolve()
        if name in ('scripts/verify_delivery.py','scripts/probe_contract.py'):
            path = run / 'source-snapshot' / path.relative_to('/')
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError('evidence hash mismatch: ' + name)
    run = ROOT / report['successful_run']
    events = [json.loads(line) for line in (run / 'guard.jsonl').read_text().splitlines()]
    terminal = [x for x in events if x['event'] == 'terminal']
    if len(terminal) != 1 or not terminal[0]['normal'] or not terminal[0]['clean']:
        raise ValueError('guardian did not finish normally')
    if terminal[0]['reservation']['status'] != 'held' or terminal[0]['reservation']['charged_seconds'] != 1800:
        raise ValueError('guardian reservation was not fully held')
    if json.loads((run / 'observer-terminal.json').read_text())['returncode'] != 0:
        raise ValueError('observer failed')
    resource = json.loads((run / 'resource-summary.json').read_text())
    if resource['errors'] or not resource['attribution_proven']:
        raise ValueError('resource attribution failed')
    for name in ('source', 'input'):
        before = json.loads((run / (name + '-manifest.json')).read_text())
        after = json.loads((run / (name + '-manifest-after.json')).read_text())
        if before != after:
            raise ValueError(name + ' changed during run')
        for path, digest in before.items():
            actual = run / 'source-snapshot' / Path(path).relative_to('/') if name == 'source' else Path(path)
            if hashlib.sha256(actual.read_bytes()).hexdigest() != digest:
                raise ValueError(name + ' manifest mismatch: ' + path)
            # Executed diagnosis code and all frozen baseline files must still
            # match. Later candidate files/CPU-only validators may evolve, while
            # the immutable snapshot retains the original complete manifest.
            runtime_names = {'model_probe.py','diagnostic_checks.py','payload_diagnosis.py',
                             'observe_diagnosis.py','launch_diagnosis.py','probe_protocol.json',
                             'dispatch_instrumentation.py'}
            if name == 'source' and (not Path(path).is_relative_to(ROOT) or Path(path).name in runtime_names):
                if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
                    raise ValueError('executed source drift: ' + path)
    result = json.loads((run / 'probe-results.json').read_text())
    from probe_contract import require_complete_diagnosis
    require_complete_diagnosis(result)
    if report['status'] != 'complete':
        raise ValueError('diagnosis incomplete: ' + '; '.join(report['remaining']))
    contract = json.loads((ROOT / 'reports/numerical-contract.json').read_text())
    if contract['calibration_sha256'] != report['evidence_sha256'][report['successful_run']+'/probe-results.json']:
        raise ValueError('numerical contract is not bound to measured calibration')
    calibration_rows = [r for c in result['full_model_calibration'] for r in c['rows']]
    expected = dict(max_abs=max(.125,2*max(r['max_abs'] for r in calibration_rows)),
                    nrmse=max(.01,2*max(r['nrmse'] for r in calibration_rows)),
                    min_cosine=1-max(.0001,2*max(1-r['cosine'] for r in calibration_rows)))
    if contract['logits'] != expected or contract['candidate_tested'] is not False:
        raise ValueError('numerical gate changed from pre-candidate calibration')
    from audit_ledger import LEDGER, reconcile
    ledger = json.loads(LEDGER.read_text())
    reconciled = reconcile(ledger)
    for row in reconciled:
        if row['error'] or row['ledger_status'] == 'reserved':
            raise ValueError('unresolved canonical guardian accounting')
    own = [r for r in ledger['launches'] if Path(r['label']) == run]
    if len(own) != 1 or own[0]['id'] != terminal[0]['reservation']['id'] or own[0]['status'] != 'held' or own[0]['charged_seconds'] != 1800:
        raise ValueError('diagnosis canonical reservation mismatch')
    baseline = json.loads((ROOT / report['baseline_result']).read_text())
    if baseline['events'] != report['baseline']['events'] or baseline['seconds'] != report['baseline']['seconds'] or not baseline['all_horizons_covered']:
        raise ValueError('complete workload reference mismatch')
    if not report.get('ranking') or not report.get('limitations') or not contract.get('strict_checks'):
        raise ValueError('missing diagnosis decisions or correctness contract')
    print('diagnosis verified: 24 windows, 8 Graph profiles, independent CUDA RNG and 512 teacher steps; no speedup claim')


def verify_guarded_candidate_run(relative, current_sources):
    from launch_diagnosis import file_digest
    from audit_ledger import LEDGER
    run=ROOT/relative
    events=[json.loads(x) for x in (run/'guard.jsonl').read_text().splitlines()]
    terminal=[e for e in events if e.get('event')=='terminal']
    if len(terminal)!=1 or not terminal[0]['normal'] or not terminal[0]['clean']:
        raise ValueError('candidate guardian did not finish normally')
    if json.loads((run/'observer-terminal.json').read_text())['returncode']!=0:
        raise ValueError('candidate observer failed')
    collector=json.loads((run/'collect-terminal.json').read_text())
    resource=json.loads((run/'resource-summary.json').read_text())
    if collector['returncode'] or not collector['source_unchanged'] or not collector['inputs_unchanged'] or resource['errors'] or not resource['attribution_proven'] or resource['samples']<1:
        raise ValueError('candidate collector/resource evidence failed')
    ledger=json.loads(LEDGER.read_text())
    records=[r for r in ledger['launches'] if Path(r['label'])==run]
    if len(records)!=1 or records[0]['id']!=terminal[0]['reservation']['id'] or records[0]['status']!='held' or records[0]['charged_seconds']!=1800:
        raise ValueError('candidate canonical charge mismatch')
    for kind in ('source','input'):
        before=json.loads((run/(kind+'-manifest.json')).read_text())
        after=json.loads((run/(kind+'-manifest-after.json')).read_text())
        if before!=after: raise ValueError('candidate manifest drift')
        for name,digest in before.items():
            path=Path(name)
            original=run/'source-snapshot'/path.relative_to('/') if kind=='source' else path
            if file_digest(original)!=digest:raise ValueError('candidate archived/input hash mismatch: '+name)
            if kind=='source' and (not path.is_relative_to(ROOT) or str(path.relative_to(ROOT)) in current_sources):
                if file_digest(path)!=digest:raise ValueError('candidate executed code drift: '+name)
    return run


def require_tensorcore_short(result, limits):
    import math
    if result.get('status')!='screen_complete' or result.get('backend')!='triton':
        raise ValueError('real Triton screen missing')
    expected={(c,b) for c in (128,4096) for b in (4,8,16)}
    checks=result.get('checks',[])
    if len(checks)!=6 or {(r['context'],r['batch']) for r in checks}!=expected:
        raise ValueError('teacher forcing cases missing')
    def numerical(row):
        if row.get('finite') is not True or any(not math.isfinite(row[k]) for k in ('nrmse','max_abs','cosine')):
            raise ValueError('nonfinite candidate numeric evidence')
        if row['nrmse']>limits['nrmse'] or row['max_abs']>limits['max_abs'] or row['cosine']<limits['min_cosine']:
            raise ValueError('predeclared numerical gate failed')
    for check in checks:
        rows=check['rows']
        if len(rows)!=256 or {r['step'] for r in rows}!=set(range(256)):
            raise ValueError('incomplete teacher window')
        for row in rows:numerical(row)
        if not check['positions_equal'] or not check['finite_cache']:
            raise ValueError('cache check failed')
        cache=check['cache']
        if not cache['untouched_prefix_and_tail'] or not cache['nonalias'] or not cache['positions_equal'] or not cache['rows']:
            raise ValueError('cache isolation evidence failed')
        for row in cache['rows']:
            if row['finite'] is not True or not math.isfinite(row['nrmse']) or row['nrmse']>limits['nrmse']:
                raise ValueError('cache numerical gate failed')
    timing=result['timings']
    wanted={(c,b,a,r) for c,b in expected for a in ('baseline','candidate') for r in range(3)}
    if len(timing)!=len(wanted) or {(r['context'],r['batch'],r['arm'],r['repeat']) for r in timing}!=wanted:
        raise ValueError('paired timing repeats missing')
    from probe_contract import validate_window
    for row in timing:validate_window(row)
    primitive=result['primitives']
    if len(primitive)!=21 or {(r['batch'],r['operator']) for r in primitive}!={(b,k) for b in (1,2,4,8,16,32,64) for k in ('out','w2','ffn')}:
        raise ValueError('primitive scaling coverage missing')
    for row in primitive:
        metrics=row['metrics']
        if metrics['finite'] is not True or not math.isfinite(metrics['nrmse']) or metrics['nrmse']>limits['nrmse'] or metrics['cosine']<limits['min_cosine']:
            raise ValueError('primitive numerical gate failed')
        if len(row['timings'])!=6 or {(t['arm'],t['repeat']) for t in row['timings']}!={(a,r) for a in ('baseline','candidate') for r in range(3)}:
            raise ValueError('primitive timing repeats missing')
        if any(not math.isfinite(t['milliseconds']) or t['milliseconds']<=0 for t in row['timings']):
            raise ValueError('primitive timing invalid')
        if row['batch']==1 and row['b1_fallback_exact'] is not True:
            raise ValueError('B1 fallback changed')
        enabled=row['batch']>=(4 if row['operator']=='ffn' else 8)
        if enabled and row['tensorcore_ptx'] is not True:
            raise ValueError('actual BF16 Tensor Core evidence missing')
    boundaries=result['boundaries']
    if len(boundaries)!=2 or {r['context'] for r in boundaries}!={128,4096}:
        raise ValueError('capacity contexts missing')
    for row in boundaries:
        if row['invalid_rejections']!=[True]*3 or row['frozen_b1_exact_steps']!=32 or len(row['capacity_steps'])!=2:
            raise ValueError('capacity/index/B1 checks failed')
        for step in row['capacity_steps']:numerical(step)
        if not row['refresh']['finite'] or row['refresh']['nrmse']>limits['nrmse']:
            raise ValueError('cache refresh failed')


def verify_tensorcore():
    from launch_diagnosis import file_digest
    report=json.loads((ROOT/'reports/tensorcore.json').read_text())
    if report.get('status')!='complete':raise ValueError('Tensor Core delivery incomplete')
    for name,digest in report['evidence_sha256'].items():
        if file_digest(ROOT/name)!=digest:raise ValueError('candidate evidence hash mismatch: '+name)
    core={'src/tensorcore_linear.py','src/tensorcore_kernels.py','scripts/tensorcore_probe.py',
          'scripts/tensorcore_boundaries.py','scripts/tensorcore_primitive_probe.py'}
    short=verify_guarded_candidate_run(report['short_run'],core)
    full=verify_guarded_candidate_run(report['full_run'],set(report['source_files']))
    result=json.loads((short/'candidate-results.json').read_text())
    limits=json.loads((ROOT/'reports/numerical-contract.json').read_text())['logits']
    require_tensorcore_short(result,limits)
    for name in ('out','w2','ffn'):
        ptx=(short/(name+'-batch16.ptx')).read_text()
        if 'mma.sync' not in ptx or 'bf16' not in ptx:raise ValueError('BF16 PTX missing')
    pair=json.loads((full/'full-results.json').read_text())
    if pair['status']!='paired_full_horizon_complete' or [r['arm'] for r in pair['arms']]!=['baseline','candidate']:
        raise ValueError('full paired experiment missing')
    for arm in pair['arms']:
        record=json.loads((full/arm['result']).read_text())
        trajectories=json.loads((full/arm['arm']/'repeat-1/trajectories.json').read_text())
        if not record['complete'] or not record['all_horizons_covered'] or record['path_count']!=64 or len(trajectories)!=64:
            raise ValueError('complete 64-path horizon missing')
        if not record['cuda_synchronized_boundaries'] or not record['final_observation_included'] or record['seconds']<=0 or record['events']<=0:
            raise ValueError('full timing boundary invalid')
        if arm['seconds']!=record['seconds'] or arm['events']!=record['events'] or arm['events_per_second']!=record['events']/record['seconds']:
            raise ValueError('full result summary mismatch')
    print('Tensor Core stage verified: 1536 teacher steps, 21 operator cases, cache/B1 boundaries and one complete four-security pair; final acceptance pending')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage')
    parser.add_argument('--all', action='store_true')
    args = parser.parse_args()
    if args.all or args.stage == 'pool':
        spec = importlib.util.spec_from_file_location('direct_evidence', ROOT/'reports/verify_direct.py')
        direct = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(direct)
        if args.all:
            verify_diagnosis()
            verify_tensorcore()
        pool_report = direct.verify_pool()
        if args.all:
            direct.verify_final(pool_report)
        return
    if args.stage == 'tensorcore' and not args.all:
        verify_tensorcore()
        return
    if args.stage == 'diagnose' and not args.all:
        verify_diagnosis()
        return
    if args.all or args.stage not in ('entry', 'probe'):
        raise SystemExit('stage not implemented: ' + str(args.stage or 'all'))
    report = json.loads((ROOT / 'reports/entry.json').read_text())
    for field in ('stage', 'status', 'gpu_execution', 'canonical_budget', 'canonical_guard',
                  'accepted_guardian', 'safety', 'payload_contract', 'cpu_tests', 'not_implemented'):
        if field not in report:
            raise ValueError('missing report field: ' + field)
    if report['stage'] != 'entry' or report['gpu_execution'] is not False:
        raise ValueError('invalid entry report')
    spec = importlib.util.spec_from_file_location('delivery_entry', ROOT / 'scripts/launch_diagnosis.py')
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    for field, actual in [('canonical_budget', Path(sys.modules['timing_budget'].__file__)),
                          ('canonical_guard', Path(sys.modules['timing_guard'].__file__)),
                          ('accepted_guardian', entry.ACCEPTED)]:
        if (ROOT / report[field]).resolve() != actual.resolve() or not actual.is_file():
            raise ValueError('incorrect reference: ' + field)
    suite = unittest.defaultTestLoader.discover(str(ROOT / 'tests'))
    if suite.countTestCases() == 0:
        raise ValueError('no tests discovered')
    if not (ROOT / 'repro.sh').is_file() or not report['payload_contract'].get('argv') or not report['payload_contract'].get('environment'):
        raise ValueError('missing entry contract')
    if args.stage == 'probe':
        from probe_contract import validate_protocol
        validate_protocol(json.loads(entry.PROTOCOL.read_text()))
        probe = json.loads((ROOT / 'reports/probe.json').read_text())
        if probe.get('status') != 'implemented_not_measured' or probe.get('gpu_execution') is not False:
            raise ValueError('probe implementation is not measurement evidence')
        import ast
        for name in ('payload_diagnosis.py', 'model_probe.py', 'probe_contract.py', 'observe_diagnosis.py'):
            path = ROOT / 'scripts' / name
            ast.parse(path.read_text(), filename=str(path))
        if not entry.tracking_ready() or not probe.get('commands') or not probe.get('metrics'):
            raise ValueError('incomplete probe contract')
        if not (ROOT / 'tests/test_probe.py').is_file():
            raise ValueError('probe tests missing')
    print(f'{args.stage} implementation verified; {suite.countTestCases()} tests discovered; GPU execution not claimed')


if __name__ == '__main__':
    main()
