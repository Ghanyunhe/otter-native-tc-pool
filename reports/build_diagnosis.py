"""Rebuild diagnosis documents from immutable guarded measurement evidence."""
import hashlib
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'raw/diagnosis-final-v1'
BASELINE = ROOT.parent / 'native_batch_continuous_20261128/raw/multi-sequential-r1/worker/repeat-1/result.json'

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def write(name, value):
    (ROOT / 'reports' / name).write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')

result = json.loads((RUN/'probe-results.json').read_text())
baseline = json.loads(BASELINE.read_text())
cal = [r for c in result['full_model_calibration'] for r in c['rows']]
limits = dict(max_abs=max(.125,2*max(r['max_abs'] for r in cal)),
              nrmse=max(.01,2*max(r['nrmse'] for r in cal)),
              min_cosine=1-max(.0001,2*max(1-r['cosine'] for r in cal)))
write('numerical-contract.json', dict(version=1, status='frozen_before_candidate',
    candidate_tested=False, calibration=str((RUN/'probe-results.json').relative_to(ROOT)),
    calibration_sha256=digest(RUN/'probe-results.json'), logits=limits,
    derivation='Twice worst measured full-model standard BF16 B16 vs frozen BF16 B1 error; floors max_abs=.125, nrmse=.01, cosine_error=.0001. No candidate data used.',
    calibration_scope='case0 contexts128/4096, 256 teacher steps each, identical starting prefill; standard F.linear BF16 batch16, shared attention implementation. Not FP32 full-model accuracy.',
    projection_reference='Separate real-activation standard BF16 versus FP32 projection measurements are in calibration[].',
    candidate_checks=['Single step and 256-1024 teacher steps using identical tokens, including compression and capacity/refresh boundaries.',
        'Check each step and worst row against all three logit bounds; retain first failing inputs and outputs.',
        'Finite floating state and BF16 compute; changed active cache values use normalized RMS <= logit nrmse bound; validate layout and active extents explicitly.',
        'No rescaling of these gates using candidate outputs. An unexpected baseline failure requires diagnosis, not silent widening.',
        'Complete full-horizon and original IC/RankIC checks with seed noise controls remain required; numerical gates do not establish business equivalence.'],
    strict_checks=['Exact masks, token indices, lengths and compression metadata.',
        'Per-path generator identity and draw counts, reorder/independent-stream invariance for instrumentation-only changes.',
        'Untouched/padded slots bitwise unchanged; no alias between mutable path states.',
        'Generation-safe slot reuse, delayed/error completion and cleanup if enabled.'],
    independent_approval='Supervisor technical contract under approved plan; independent final review remains required. The earlier calibration draft was never approved.'))
profiles=[]
for row in result['graph_profiles']:
    plain=statistics.median(r['gpu_interval_ms']/r['steps'] for r in row['pairs'] if r['arm']=='plain')
    instrumented=statistics.median(r['gpu_interval_ms']/r['steps'] for r in row['pairs'] if r['arm']=='instrumented')
    labels={k for s in row['segments'] for k in s['milliseconds']}
    profiles.append(dict(context=row['context'],batch=row['batch'],plain_ms=plain,
        instrumented_ms=instrumented, overhead_ms=instrumented-plain, overhead_ratio=instrumented/plain-1,
        category_medians_ms={k:statistics.median(s['milliseconds'].get(k,0) for s in row['segments']) for k in sorted(labels)}))
failures=['raw/measure-profile-01','raw/measure-events-v2']
evidence=[RUN/n for n in ['probe-results.json','guard.jsonl','observer-terminal.json','resource-summary.json',
    'source-manifest.json','source-manifest-after.json','input-manifest.json','input-manifest-after.json','cuda-device.json']]
evidence += [BASELINE, ROOT/'reports/numerical-contract.json', ROOT/'scripts/verify_delivery.py',ROOT/'scripts/probe_contract.py']
for failure in failures:
    evidence += [ROOT/failure/n for n in ('guard.jsonl','stderr.log')]
ranking=[dict(rank=1,candidate='BF16 Tensor Core batch linear projections and FFN',
    evidence='Native B16 qkv/out/ffn/w2 are independently row-dispatched. Graph intervals identify substantial linear work; B16 per-step decode is far slower than the optimized B1 path. Standard BF16 batch reference gives a pre-candidate numerical envelope.',
    expectation='Test F.linear or Triton dot for batches>=2, retaining frozen B1. No quantified total speedup until full runs; long-context attention and event overhead limit attribution.'),
    dict(rank=2,candidate='Restore sampling fast-path eligibility at dispatch boundary',
    evidence='Instance _sample wrapper disables inner fast epilogue even though outer sampler Graph survives. Plain and repaired tokens/RNG match; three CUDA streams remain isolated under reordered and extra draws.',
    expectation='Include corrected instrumentation control in full comparisons; do not attribute its gain to Tensor Core kernels.'),
    dict(rank=3,candidate='Larger persistent pool to reduce long B1 tail, after batch kernels improve',
    evidence=f"Baseline has {baseline['single_remaining_frozen_a_steps']} frozen B1 steps versus {baseline['graph_replays']} native batch replays, and only {baseline['migrations']} cache migrations. A fixed pool may improve scheduling occupancy; eliminating migration alone has limited opportunity.",
    expectation='Bounded B32/B64 screening; current small-batch native latency and heterogeneous contexts may erase gains. Do not implement async or larger pool without measured benefit.'),
    dict(rank=4,candidate='CPU pipeline or token transfer overlap',
    evidence='Baseline host_control_and_token_wait is 324.98s but includes GPU waiting; simulator/state CPU intervals overlap that bucket. Short CPU book measurements exclude device wait.',
    expectation='No CPU-bound claim or mandatory async rewrite. Only revisit after linear and sampling full-task measurements.')]
limitations=['Controlled B16/B8/B4/B1 windows are not an observed shrinking schedule. Actual complete-task batch frequencies are separately included.',
 'Contexts 128/4096 do not cover every production context up to 16384; extrapolations are screening evidence only.',
 'External event nodes perturb Graph scheduling substantially. Category intervals include event overhead and are not exact production kernel sums. Raw paired controls expose that overhead; category medians must not be added as a total.',
 'Eager event attribution includes host launch gaps and is excluded from candidate ranking.',
 'Historical complete baseline has one measured run. 434.82s is not a new repeated baseline or a demonstrated speedup.',
 'Full-model calibration uses standard BF16 projections plus shared attention/prefill; it is not an FP32 whole-model oracle or business-equivalence proof.',
 'Profiler signal11 traces remain exploratory; failure evidence is retained. A later calibration reporting shape error also failed closed and was fixed with a broadcast/worst-row regression.',
 'No Tensor Core candidate, fixed pool, repeated full-task speedup or IC/RankIC acceptance is claimed by this diagnosis.']
report=dict(status='complete',successful_run=str(RUN.relative_to(ROOT)),failed_profiler_run=failures[0],
    preserved_failures=failures,evidence_sha256={str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else '../'+str(p.relative_to(ROOT.parent)):digest(p) for p in evidence},
    baseline_result='../'+str(BASELINE.relative_to(ROOT.parent)),
    baseline={k:baseline[k] for k in ('seconds','events','path_count','migrations','graph_replays','actual_native_replay_batches','single_remaining_frozen_a_steps','timings')},
    profiles=profiles,numerical_contract='reports/numerical-contract.json',ranking=ranking,limitations=limitations,remaining=[],
    next_stage='tensorcore',overall_project_complete=False)
write('diagnosis.json',report)
lines=['# OTTER measured diagnosis', '',
 'Diagnosis complete; optimization and project acceptance remain pending. All claims below are bounded to the recorded evidence.', '',
 '## Evidence and sampling', '',
 '`raw/diagnosis-final-v1` completed under the accepted guardian, real observer and canonical 1800-second reservation. Source/input manifests and immutable source snapshots accompany the run. The read-only verifier reconciles current canonical records with actual terminals.', '',
 'The old instance wrapper rejects the inner sampling fast path; an outer sampling CUDA Graph still exists. Plain and dispatch-instrumented sampling produce identical tested tokens and CUDA RNG states. Three independent CUDA streams also pass reordering and extra-draw isolation checks. These tests use real model logits and the real support mask.', '',
 '## Graph timing', '',
 'CUDA external event nodes replace the failed CUPTI profiler path. Both full and compression-skipping B1 graphs are covered. Instrumented and plain logits and cache tensors match bitwise in tested replay windows. Interleaved matched timing controls quantify instrumentation cost.', '',
 '| Context | Batch | Plain ms/step | Instrumented ms/step | Added ms/step |',
 '|---:|---:|---:|---:|---:|']
for p in profiles:
    lines.append(f"| {p['context']} | {p['batch']} | {p['plain_ms']:.4f} | {p['instrumented_ms']:.4f} | {p['overhead_ms']:.4f} |")
lines += ['', 'Category event intervals contain instrumentation overhead. They support a coarse screening priority, not exact production-time percentages. Eager category measurements contain host gaps and are not used as Graph kernel evidence.', '',
 '## Full-model numerical contract', '',
 f"Two 256-step teacher-forcing calibrations compare frozen fast BF16 B1 with standard BF16 B16: worst absolute logit difference {max(r['max_abs'] for r in cal):.6f}, worst normalized RMS {max(r['nrmse'] for r in cal):.6f}, minimum cosine {min(r['cosine'] for r in cal):.9f}. Separate projections include an FP32 reference. Repeated 32-token traces are controlled numerical tests, not complete rolling simulations.", '',
 f"`numerical-contract.json` freezes per-step/per-row limits before candidate evaluation: max absolute {limits['max_abs']:.6f}, normalized RMS {limits['nrmse']:.6f}, minimum cosine {limits['min_cosine']:.9f}. Strict structural/RNG/isolation checks are additional requirements. The earlier draft is superseded; it never represented independent approval.", '',
 '## Complete-workload context and priority', '',
 'The existing recommended four-security/64-path complete 30-minute run took 434.823s for 920,815 events. It contains 75,085 native batch replays, 76,221 B1 tail steps and 64 migrations. The report includes its actual batch histogram. The 324.98s host-control/token-wait bucket includes device waiting, while simulator/state CPU times overlap it; these values must not be added as exclusive categories.', '']
for r in ranking:
    lines += [f"{r['rank']}. **{r['candidate']}** — {r['evidence']} {r['expectation']}"]
lines += ['', '## Limitations and reproduction', '']+[f'- {l}' for l in limitations]+['',
 'CPU: `bash repro.sh --cpu`; delivery: `python scripts/verify_delivery.py --stage diagnose`; explicit new guarded measurement: `bash repro.sh --gpu UNIQUE_KEY` using the fixed bench interpreter in the script. Rebuild this report with `python reports/build_diagnosis.py` only from the pinned immutable final run. No source/data or failed record is overwritten.']
(ROOT/'reports/diagnosis.md').write_text('\n'.join(lines)+'\n')
