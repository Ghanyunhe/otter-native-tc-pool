# Masked correctness probe draft

`masked_pool_probe.py` is executable through its `run(output)` worker entry or CLI `--output`. It calls the existing guardian `require_guard(output)` before importing Torch or loading the model. Parent must integrate it into the existing monitored collector/launcher and source manifests; a direct unguarded command is not an execution path. This child has not launched any GPU work.

Copy into `scripts/` only when the live source-frozen run is complete. It expects `masked_pool` on the import path (normally parent-integrated `src/masked_pool.py`), the compiled hash-bound QKV library and the original numerical contract. Existing `pool_backend` provides >B16 attention/head chunking. Keep `pool_timing.start_fresh` active.

Evidence produced if the run succeeds:

- Original five dense reference cases: B1 at contexts128 and4096; B16/B32/B64 mixed contexts; 256 steps each (1280 total). Full per-path cache, position and untouched prefix/tail checks remain.
- Additional 256 changing-mask B16 Graph replays against sixteen independently captured native B1 references. Masks include two-active-row cases, alternating rows, clustered holes and 15-active-row cases. All rows advance >=64 times, crossing compression update boundaries.
- Every changing-mask replay snapshots all inactive persistent key/value/raw/compressed KV, gap and next-length tensors and compares bitwise afterward. Active logits are checked every step; active cache and untouched prefix/tail are checked at the end. Capture restoration and invalid mask/token rejection are explicit checks.
- Actual lifecycle transitions retain the v3 real fresh prefill check, nonready rows, finish/release, slot reuse, generation rejection and synthetic end-capacity cases. Added global-B1 detach executes the scheduler callback and compares its logits/cache to reference, verifies a new cache pointer and no remaining bound slots. This callback uses native B1; it is not a claim of the frozen full rolling runner's singleton path performance.
- Existing independent sampling uses real CUDA streams and per-path generators, verifies reorder invariance, isolated perturbation and actual sampling Graph creation. The teacher-forcing loop itself does not sample.

Dense/lifecycle output filenames remain `pool-progress.json` and `pool-results.json` for collector compatibility; candidate identity is `masked_fixed_slots` and success status is `masked_pool_correctness_passed`. Sparse progress uses `masked-progress.json`. Validators must explicitly understand this status and must not reuse unmasked success evidence.

CPU-only verification: one coverage test passed, proving all 256 scheduled masks are nonempty with inactive holes, every adjacent mask changes, both sparse/dense-hole cases occur, and each row receives >=64 active steps. Python AST checks passed. This does not establish GPU correctness, kernel memory safety, runtime integration or performance. GPU failures must retain collector evidence and must not be represented as passing probes.
