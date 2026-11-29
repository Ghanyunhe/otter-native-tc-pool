# OTTER direct-execution results

Explicit candidate selection supported by all measured latency pairs and completed IC/noise evidence; no broad equivalence claim.

Candidate: masked_fixed_slots, native, pool capacity 64. Each arm completes the same four-security MC16, 30-minute workload.

| Seed offset | Baseline seconds | Candidate seconds | Latency ratio | Baseline events | Candidate events | Throughput ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 379.249 | 325.212 | 0.8575 | 920815 | 920815 | 1.1662 |
| 100 | 455.929 | 363.020 | 0.7962 | 1011102 | 1011102 | 1.2559 |
| 200 | 326.977 | 277.370 | 0.8483 | 870165 | 870165 | 1.1789 |

Instrumentation control: original wrapper 433.199 seconds; corrected dispatch 379.249 seconds, both 920815 events. This single control is separate from pool gains. All pool comparisons use the corrected baseline.

## Memory, independent warmup and tail

| Run | Independent warmup seconds | Allocator max GiB | Sampled process max MiB | Frozen B1 tail steps |
| --- | ---: | ---: | ---: | ---: |
| raw/direct-baseline-s0 | 8.666 | 8.777 | 11712 | 76221 |
| raw/masked-native64-s0 | 5.540 | 6.772 | 7914 | 64436 |
| raw/direct-baseline-s100 | 8.436 | 8.776 | 11898 | 62920 |
| raw/masked-native64-s100 | 5.779 | 6.772 | 9782 | 45821 |
| raw/direct-baseline-s200 | 7.801 | 8.776 | 11822 | 15754 |
| raw/masked-native64-s200 | 6.006 | 6.772 | 7894 | 9768 |

Per-security latency, actual batch sizes, slot-copy counters and raw timing buckets are in `final.json`.

## IC, failures and scope

Original-definition IC/RankIC and independent-seed noise results: [reports/ic-results.json](/hanv/hyh/projects/otterv2_migration_20261125/native_tc_pool_20261129/reports/ic-results.json). The report preserves archived labels, missingness, event rejection counts and return distributions.

7 failed guarded experiments are retained and indexed in `final.json`; none is relabeled as successful.

- Four prepared securities on one trading day with MC16 full 30-minute forecasts; no market-wide or statistical equivalence claim.
- Three seed groups are bounded evidence, not a universal speedup guarantee; all pair results remain visible.
- The fixed tile cost table is heuristic and seeded from an earlier Triton proxy; native performance is measured directly, not inferred from those estimates.
- Sampled trajectories can diverge: total task latency, event counts and event-normalized throughput are distinct measurements.
- The startup_seconds field records independent driver warmup only, not full cold start. Model/input loading and disk serialization are outside it and included in guardian elapsed time; task timing uses synchronized endpoints.
- Host timing buckets overlap simulator/state work and include waits; they are not additive GPU kernel timings.
- NVML maxima are discrete process-memory samples; allocator maxima are reported separately.
- Tail step counts and per-security completion times are available; no independently isolated tail wall-time measurement is claimed.
- The IC report is descriptive and includes independent-seed reference noise; no new business tolerance or noninferiority conclusion is inferred.
- Failed runs retain original errors, raw files and full canonical charges; excluded variants are not averaged into the selected candidate.
- Seed0 runs and the original-instrumentation control precede expanded compiled-artifact manifests. Frozen attention and simulator binaries were independently reconciled; missing historical before/after bindings were not reconstructed. Later pairs and numerical proof explicitly seal the202 precompiled artifacts in both manifests.

Independent final review is a separate completion condition; assembling this report does not fabricate its approval.
