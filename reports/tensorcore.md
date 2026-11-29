# BF16 Tensor Core candidate

Stage evidence complete. Not recommended: the first complete pair has higher latency despite higher event throughput. Keep opt-in only for bounded pool screening; final performance acceptance remains pending.

The opt-in implementation uses BF16 Tensor Core dot products with FP32 accumulation for out/w2 at B>=8 and fused FFN at B>=4. It preserves Linear -> BF16, SiLU -> BF16, product -> BF16 rounding. B1 retains the frozen path. PTX files in the guarded short run record actual BF16 mma.sync instructions.

The six 256-step teacher-forcing cases pass the pre-candidate contract (worst NRMSE 0.019661, max absolute 0.125000). Cache numerical/position/nonalias and untouched-prefix/tail checks pass. Controlled final-slot/refresh checks and frozen B1 parity pass at both contexts. Primitive screens cover B1/2/4/8/16/32/64.

## Short Graph windows

| Context | Batch | Baseline ms/step | Candidate ms/step |
|---:|---:|---:|---:|
| 128 | 4 | 1.7384 | 1.6993 |
| 128 | 8 | 2.0241 | 1.9409 |
| 128 | 16 | 2.5645 | 2.1150 |
| 4096 | 4 | 2.3054 | 2.2606 |
| 4096 | 8 | 2.5959 | 2.5111 |
| 4096 | 16 | 3.1519 | 2.6864 |

## Complete four-security paired smoke

| Arm | Seconds | Events | Events/second |
|---|---:|---:|---:|
| baseline | 379.772 | 920815 | 2424.6 |
| candidate | 393.341 | 979452 | 2490.1 |

Both arms contain 64 paths with the full 30-minute horizon. Both use repaired sampling instrumentation; this avoids attributing instrumentation changes to Tensor Core work. Warmup and final serialization are outside the reported timing and retained separately. GPU synchronization and final observations are inside the measurement boundary.

The first F.linear-only candidate had no measured short-window benefit. Its raw data and the original incomplete handoff are preserved. This Triton candidate changes an additional measured bottleneck (FFN), without changing attention, sampling, weights, dtype or horizon.

## Limitations

- One full pair only. Final three interleaved pairs, original baseline control and IC/RankIC plus seed-noise checks remain mandatory.
- B32/B64 measurements are isolated projection/FFN operators, not a larger-batch full model or pool implementation.
- Capacity tests use a controlled synthetic final-slot cache, not a real 16k teacher prefill.
- Normal BF16 changes can alter event counts and sampled paths. Report event throughput separately from latency.
- The short-run and full-run snapshots differ only by full-run entry support and helper additions; primitive/model candidate source hashes are checked against both.
- scope_consistent=False on GPU steps reflects new raw outputs; accepted evidence requires unchanged collector source/input manifests and genuine clean terminals.

Reproduce explicitly with the fixed bench Python: `scripts/launch_tensorcore.py --key UNIQUE_KEY --backend triton --mode short|full --enable-gpu`. Default GPU entry remains disabled without the flag. Independent stage verification: `scripts/verify_delivery.py --stage tensorcore`.
