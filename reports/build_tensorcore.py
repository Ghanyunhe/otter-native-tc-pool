"""Rebuild the bounded candidate report from completed guarded runs."""
import hashlib
import json
import statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SHORT=ROOT/'raw/tensorcore-triton-v2'
FULL=ROOT/'raw/tensorcore-full-pair-v1'

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def write(name,value):
    (ROOT/'reports'/name).write_text(json.dumps(value,indent=2)+'\n')

short=json.loads((SHORT/'candidate-results.json').read_text())
full=json.loads((FULL/'full-results.json').read_text())
model=[]
for context in (128,4096):
    for batch in (4,8,16):
        timing={arm:statistics.median(r['gpu_interval_ms']/r['steps'] for r in short['timings']
            if r['context']==context and r['batch']==batch and r['arm']==arm) for arm in ('baseline','candidate')}
        model.append(dict(context=context,batch=batch,**timing))
source_files=['src/tensorcore_linear.py','src/tensorcore_kernels.py','scripts/tensorcore_probe.py',
    'scripts/tensorcore_primitive_probe.py','scripts/tensorcore_boundaries.py','scripts/tensorcore_full_task.py',
    'scripts/launch_tensorcore.py','scripts/payload_tensorcore.py','src/timing_multi.py']
refs=[ROOT/f for f in source_files]+[ROOT/'reports/numerical-contract.json']
for directory in (SHORT,FULL):
    refs += [directory/n for n in ('guard.jsonl','observer-terminal.json','resource-summary.json','collect-terminal.json',
        'source-manifest.json','source-manifest-after.json','input-manifest.json','input-manifest-after.json')]
refs += [SHORT/'candidate-results.json',FULL/'full-results.json']
for arm in ('baseline','candidate'):
    refs += [FULL/arm/'repeat-1'/name for name in ('result.json','trajectories.json')]
    refs += [FULL/arm/'warmup.json']
checks=[r for c in short['checks'] for r in c['rows']]
limits=json.loads((ROOT/'reports/numerical-contract.json').read_text())['logits']
report=dict(status='complete',candidate='triton BF16 out/w2 for B>=8 and FFN for B>=4; frozen B1',
    decision='not recommended: one full pair has higher latency despite higher event throughput; keep opt-in for bounded pool screening',
    short_run=str(SHORT.relative_to(ROOT)),full_run=str(FULL.relative_to(ROOT)),
    evidence_sha256={str(p.relative_to(ROOT)):sha(p) for p in refs},source_files=source_files,
    numerical=dict(teacher_steps=len(checks),max_abs=max(r['max_abs'] for r in checks),max_nrmse=max(r['nrmse'] for r in checks),min_cosine=min(r['cosine'] for r in checks),limits=limits),
    model_windows=model,full_pair=full['arms'],
    rejected_initial='raw/tensorcore-screen-v1: F.linear out/w2 only showed no short-window benefit; retained.',
    limitations=['One full pair only. Final three interleaved pairs, original baseline control and IC/RankIC plus seed-noise checks remain mandatory.',
        'B32/B64 measurements are isolated projection/FFN operators, not a larger-batch full model or pool implementation.',
        'Capacity tests use a controlled synthetic final-slot cache, not a real 16k teacher prefill.',
        'Normal BF16 changes can alter event counts and sampled paths. Report event throughput separately from latency.',
        'The short-run and full-run snapshots differ only by full-run entry support and helper additions; primitive/model candidate source hashes are checked against both.',
        'scope_consistent=False on GPU steps reflects new raw outputs; accepted evidence requires unchanged collector source/input manifests and genuine clean terminals.'],
    overall_project_complete=False)
write('tensorcore.json',report)
a,b=full['arms']
lines=['# BF16 Tensor Core candidate', '',
 'Stage evidence complete. Not recommended: the first complete pair has higher latency despite higher event throughput. Keep opt-in only for bounded pool screening; final performance acceptance remains pending.', '',
 'The opt-in implementation uses BF16 Tensor Core dot products with FP32 accumulation for out/w2 at B>=8 and fused FFN at B>=4. It preserves Linear -> BF16, SiLU -> BF16, product -> BF16 rounding. B1 retains the frozen path. PTX files in the guarded short run record actual BF16 mma.sync instructions.', '',
 f"The six 256-step teacher-forcing cases pass the pre-candidate contract (worst NRMSE {report['numerical']['max_nrmse']:.6f}, max absolute {report['numerical']['max_abs']:.6f}). Cache numerical/position/nonalias and untouched-prefix/tail checks pass. Controlled final-slot/refresh checks and frozen B1 parity pass at both contexts. Primitive screens cover B1/2/4/8/16/32/64.", '',
 '## Short Graph windows', '',
 '| Context | Batch | Baseline ms/step | Candidate ms/step |', '|---:|---:|---:|---:|']
for r in model:lines.append(f"| {r['context']} | {r['batch']} | {r['baseline']:.4f} | {r['candidate']:.4f} |")
lines += ['', '## Complete four-security paired smoke', '',
 '| Arm | Seconds | Events | Events/second |', '|---|---:|---:|---:|']
for r in full['arms']:lines.append(f"| {r['arm']} | {r['seconds']:.3f} | {r['events']} | {r['events_per_second']:.1f} |")
lines += ['', 'Both arms contain 64 paths with the full 30-minute horizon. Both use repaired sampling instrumentation; this avoids attributing instrumentation changes to Tensor Core work. Warmup and final serialization are outside the reported timing and retained separately. GPU synchronization and final observations are inside the measurement boundary.', '',
 'The first F.linear-only candidate had no measured short-window benefit. Its raw data and the original incomplete handoff are preserved. This Triton candidate changes an additional measured bottleneck (FFN), without changing attention, sampling, weights, dtype or horizon.', '', '## Limitations', '']
lines += ['- '+v for v in report['limitations']]
lines += ['', 'Reproduce explicitly with the fixed bench Python: `scripts/launch_tensorcore.py --key UNIQUE_KEY --backend triton --mode short|full --enable-gpu`. Default GPU entry remains disabled without the flag. Independent stage verification: `scripts/verify_delivery.py --stage tensorcore`.']
(ROOT/'reports/tensorcore.md').write_text('\n'.join(lines)+'\n')
