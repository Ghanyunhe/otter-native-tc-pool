"""Verify and summarize the bounded large-batch experiment after GPU timing."""
import ast
import hashlib
import json
from pathlib import Path
import sys
import verify_stage as verify

STAGE=Path(__file__).resolve().parents[1]
ROOT=STAGE.parent


def write(path,data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def main():
    primitives=verify.verify_primitives('primitives-v4')
    replay=verify.verify_replay('replay-sweep-v1','wide-ffn')
    correctness=verify.verify_correctness('correctness-ffn-v1','wide-ffn')
    comparisons=[]
    for seed in (0,100,200):
        baseline=verify.verify_full(f'full-baseline-s{seed}','baseline')
        candidate=verify.verify_full(f'full-ffn-s{seed}','wide-ffn')
        ic_path=STAGE/f'reports/ic-pair-s{seed}.json'
        ic=verify.read(ic_path)
        verify.require(ic['status']=='complete_smoke_evaluation','IC evaluation incomplete')
        for role,name in [('baseline',f'full-baseline-s{seed}'),('candidate',f'full-ffn-s{seed}')]:
            expected=STAGE/'raw'/name/'pool/inputs.json'
            verify.require(str(expected) in ic['evidence_sha256'] and ic['evidence_sha256'][str(expected)]==verify.digest(expected), 'IC run evidence binding differs')
        comparisons.append(dict(seed_offset=seed,baseline=baseline,candidate=candidate,
            latency_reduction=1-candidate['seconds']/baseline['seconds'],
            event_count_change=candidate['events']/baseline['events']-1,
            throughput_improvement=candidate['events_per_second']/baseline['events_per_second']-1,
            ic_report=str(ic_path.relative_to(STAGE)),ic_comparisons=ic['comparisons']))
    bt=sum(x['baseline']['seconds'] for x in comparisons)
    ct=sum(x['candidate']['seconds'] for x in comparisons)
    be=sum(x['baseline']['events'] for x in comparisons)
    ce=sum(x['candidate']['events'] for x in comparisons)
    for directory in ('src','scripts','tests','reports'):
        for path in (STAGE/directory).glob('*.py'):
            ast.parse(path.read_text(),filename=str(path))
    tests=(STAGE/'reports/cpu-tests-final.log').read_text()
    verify.require('Ran 21 tests' in tests and tests.rstrip().endswith('OK'),'CPU tests missing')
    report=dict(status='verified_bounded_experiment',candidate_profile='wide-ffn',
        reference='Delivered native masked slot pool, same 64 paths and original 5/30 minute horizons',
        execution_order=['full-baseline-s0','full-ffn-s0','full-ffn-s100','full-baseline-s100','full-baseline-s200','full-ffn-s200'],
        comparisons=comparisons,aggregate=dict(baseline_seconds=bt,candidate_seconds=ct,
            baseline_events=be,candidate_events=ce,latency_reduction=1-ct/bt,
            event_count_change=ce/be-1,throughput_improvement=(ce/ct)/(be/bt)-1,
            each_pair_faster=all(x['latency_reduction']>0 for x in comparisons)),
        primitives=primitives,replay=replay,correctness=correctness,cpu_tests=21,
        default_changed=False,disposition='Opt-in measured candidate; original delivered default preserved.',
        failed_runs=verify.retained_failures(),
        rejected_profiles=[name for name,passed in replay['profile_acceptance'].items() if not passed],
        limitations=[
            'Three bounded full-task seed groups on four securities and one trading day; no market-wide guarantee.',
            'TC arithmetic changes sampled trajectories; event throughput is not a fixed-work latency measurement.',
            'The fixed-token B64 replay separately holds tokens, masks and initial caches constant.',
            'Fixed-logit sampler/RNG isolation is tested at B16; it is not candidate trajectory equivalence.',
            'Original IC/RankIC and independent-seed noise are descriptive, not a noninferiority test.',
            'Initial seed-0 pair has explicitly qualified historical QKV-parent provenance; actual binary, generated source and recipe were sealed. Later runs require strict sealing.',
            'Primitive speedups exclude sampling, simulation, prefill and shrinking-batch/singleton tail.',
        ])
    evidence={}
    for directory in ('src','scripts','tests','build'):
        for path in (STAGE/directory).rglob('*'):
            if path.is_file() and '__pycache__' not in path.parts:
                evidence[str(path.relative_to(STAGE))]=verify.digest(path)
    for path in (STAGE/'reports').glob('*'):
        if path.is_file() and path.name not in ('results.json','results.md','results.html'):
            evidence[str(path.relative_to(STAGE))]=verify.digest(path)
    for run in (STAGE/'raw').iterdir():
        if not run.is_dir():continue
        for filename in ('guard.jsonl','collect-terminal.json','observer-terminal.json','resource-summary.json',
                         'source-manifest.json','input-manifest.json','full-results.json','large-dispatches.json',
                         'replay-results.json','primitive-results.json','pool-results.json'):
            path=run/filename
            if path.exists():evidence[str(path.relative_to(STAGE))]=verify.digest(path)
    report['evidence_sha256']=evidence
    write(STAGE/'reports/results.json',report)
    lines=['# Large-batch / Tensor Core result','',
           'Candidate: `wide-ffn` = large output head + large attention + BF16 Tensor Core FFN.',
           'Reference: the already optimized native masked slot pool. Original default unchanged.','',
           '| Seed offset | Reference s | Candidate s | Time reduction | Event change | Throughput gain |',
           '|---:|---:|---:|---:|---:|---:|']
    for x in comparisons:
        lines.append(f"| {x['seed_offset']} | {x['baseline']['seconds']:.3f} | {x['candidate']['seconds']:.3f} | {100*x['latency_reduction']:.2f}% | {100*x['event_count_change']:+.2f}% | {100*x['throughput_improvement']:+.2f}% |")
    lines += ['',f'Aggregate time reduction: {100*(1-ct/bt):.2f}%; aggregate event throughput gain: {100*((ce/ct)/(be/bt)-1):.2f}%.',
              '', 'Fixed-work B32/B64 replay, numerical/cache checks and actual dispatch evidence are in `results.json`.',
              '51 operator cases, 768 selected replay steps, 1536 correctness steps, 17 lifecycle checks and 21 CPU tests passed.',
              '', '## Limitations','']+['- '+s for s in report['limitations']]
    (STAGE/'reports/results.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'status':report['status'],'aggregate':report['aggregate'],'output':str(STAGE/'reports/results.json')}),flush=True)


if __name__=='__main__':main()
