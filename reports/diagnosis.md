# OTTER measured diagnosis

Diagnosis complete; optimization and project acceptance remain pending. All claims below are bounded to the recorded evidence.

## Evidence and sampling

`raw/diagnosis-final-v1` completed under the accepted guardian, real observer and canonical 1800-second reservation. Source/input manifests and immutable source snapshots accompany the run. The read-only verifier reconciles current canonical records with actual terminals.

The old instance wrapper rejects the inner sampling fast path; an outer sampling CUDA Graph still exists. Plain and dispatch-instrumented sampling produce identical tested tokens and CUDA RNG states. Three independent CUDA streams also pass reordering and extra-draw isolation checks. These tests use real model logits and the real support mask.

## Graph timing

CUDA external event nodes replace the failed CUPTI profiler path. Both full and compression-skipping B1 graphs are covered. Instrumented and plain logits and cache tensors match bitwise in tested replay windows. Interleaved matched timing controls quantify instrumentation cost.

| Context | Batch | Plain ms/step | Instrumented ms/step | Added ms/step |
|---:|---:|---:|---:|---:|
| 128 | 16 | 2.5704 | 3.5114 | 0.9410 |
| 128 | 8 | 2.0201 | 2.9493 | 0.9292 |
| 128 | 4 | 1.7376 | 2.6906 | 0.9530 |
| 128 | 1 | 0.7269 | 1.6077 | 0.8808 |
| 4096 | 16 | 3.1546 | 4.0990 | 0.9444 |
| 4096 | 8 | 2.5878 | 3.5304 | 0.9425 |
| 4096 | 4 | 2.3034 | 3.2392 | 0.9357 |
| 4096 | 1 | 0.9213 | 1.7862 | 0.8649 |

Category event intervals contain instrumentation overhead. They support a coarse screening priority, not exact production-time percentages. Eager category measurements contain host gaps and are not used as Graph kernel evidence.

## Full-model numerical contract

Two 256-step teacher-forcing calibrations compare frozen fast BF16 B1 with standard BF16 B16: worst absolute logit difference 0.125000, worst normalized RMS 0.020976, minimum cosine 0.999877155. Separate projections include an FP32 reference. Repeated 32-token traces are controlled numerical tests, not complete rolling simulations.

`numerical-contract.json` freezes per-step/per-row limits before candidate evaluation: max absolute 0.250000, normalized RMS 0.041953, minimum cosine 0.999754310. Strict structural/RNG/isolation checks are additional requirements. The earlier draft is superseded; it never represented independent approval.

## Complete-workload context and priority

The existing recommended four-security/64-path complete 30-minute run took 434.823s for 920,815 events. It contains 75,085 native batch replays, 76,221 B1 tail steps and 64 migrations. The report includes its actual batch histogram. The 324.98s host-control/token-wait bucket includes device waiting, while simulator/state CPU times overlap it; these values must not be added as exclusive categories.

1. **BF16 Tensor Core batch linear projections and FFN** — Native B16 qkv/out/ffn/w2 are independently row-dispatched. Graph intervals identify substantial linear work; B16 per-step decode is far slower than the optimized B1 path. Standard BF16 batch reference gives a pre-candidate numerical envelope. Test F.linear or Triton dot for batches>=2, retaining frozen B1. No quantified total speedup until full runs; long-context attention and event overhead limit attribution.
2. **Restore sampling fast-path eligibility at dispatch boundary** — Instance _sample wrapper disables inner fast epilogue even though outer sampler Graph survives. Plain and repaired tokens/RNG match; three CUDA streams remain isolated under reordered and extra draws. Include corrected instrumentation control in full comparisons; do not attribute its gain to Tensor Core kernels.
3. **Larger persistent pool to reduce long B1 tail, after batch kernels improve** — Baseline has 76221 frozen B1 steps versus 75085 native batch replays, and only 64 cache migrations. A fixed pool may improve scheduling occupancy; eliminating migration alone has limited opportunity. Bounded B32/B64 screening; current small-batch native latency and heterogeneous contexts may erase gains. Do not implement async or larger pool without measured benefit.
4. **CPU pipeline or token transfer overlap** — Baseline host_control_and_token_wait is 324.98s but includes GPU waiting; simulator/state CPU intervals overlap that bucket. Short CPU book measurements exclude device wait. No CPU-bound claim or mandatory async rewrite. Only revisit after linear and sampling full-task measurements.

## Limitations and reproduction

- Controlled B16/B8/B4/B1 windows are not an observed shrinking schedule. Actual complete-task batch frequencies are separately included.
- Contexts 128/4096 do not cover every production context up to 16384; extrapolations are screening evidence only.
- External event nodes perturb Graph scheduling substantially. Category intervals include event overhead and are not exact production kernel sums. Raw paired controls expose that overhead; category medians must not be added as a total.
- Eager event attribution includes host launch gaps and is excluded from candidate ranking.
- Historical complete baseline has one measured run. 434.82s is not a new repeated baseline or a demonstrated speedup.
- Full-model calibration uses standard BF16 projections plus shared attention/prefill; it is not an FP32 whole-model oracle or business-equivalence proof.
- Profiler signal11 traces remain exploratory; failure evidence is retained. A later calibration reporting shape error also failed closed and was fixed with a broadcast/worst-row regression.
- No Tensor Core candidate, fixed pool, repeated full-task speedup or IC/RankIC acceptance is claimed by this diagnosis.

CPU: `bash repro.sh --cpu`; delivery: `python scripts/verify_delivery.py --stage diagnose`; explicit new guarded measurement: `bash repro.sh --gpu UNIQUE_KEY` using the fixed bench interpreter in the script. Rebuild this report with `python reports/build_diagnosis.py` only from the pinned immutable final run. No source/data or failed record is overwritten.
