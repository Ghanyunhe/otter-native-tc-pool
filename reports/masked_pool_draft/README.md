# Masked fixed-slot draft

This directory is an isolated integration draft. It has not been compiled or run on GPU. Existing unmasked numerical and lifecycle evidence does not validate this candidate.

## Implementation

- `masked_pool.py` reuses `FixedSlots` and scheduler lifecycle methods. Dynamic programming chooses aligned dyadic tiles which may include inactive holes. Persistent KV never moves to compact holes. Every selected tile has at least one active row.
- `qkv_masked.cu` adds a graph-private int32 active-mask argument to the frozen QKV kernel and gates its persistent KV stores. Query and gate arithmetic is unchanged.
- The graph substitutes private working lengths for model computation. Inactive rows receive length 1; compression's `length - kernel_size < 0` condition skips stores. Construction rejects kernel sizes <= 1. Active lengths advance; inactive persistent lengths retain identical values. The final `copy_` does write unchanged inactive position values, so this does not claim zero physical position stores.
- Inactive scratch arithmetic and attention/head reads still execute. `physical_row_steps` counts all graph rows; `native_row_steps` counts active logical rows. `padding_compute_row_steps` and `padding_rows_executed` count the difference. `padding_cache_writes=0` is the intended KV invariant, which still requires GPU snapshots to establish.
- Cost estimates at widths 16/32/64 come from the context4096 proxy. Smaller-width costs are explicit heuristic estimates. End-to-end speedup is unknown.

## Parent integration

1. Finish any source-frozen run before copying `masked_pool.py` into `src/` and `build_masked_qkv.py` into `scripts/`. Keep `fixed_pool.py` lifecycle ownership intact. The copied `advance` body may need reconciliation if the parent changed it after this draft.
2. Keep the fresh-cache refresh fix in `pool_timing`: `_start(..., reuse_cache=None)`. Never weaken the retired-session guard to accommodate cache aliasing.
3. Run the build script with `--root ABS_PROJECT_ROOT --compile`. It generates `raw/.masked-build/qkv_masked.cu`, `.so`, `build.json` and compiler logs with the frozen arithmetic flags. It does not run kernels and refuses to overwrite an existing library. The script itself has not been executed in this child scope.
4. Explicitly include generated `.cu`, `.so` and `build.json` in guarded hash manifests. The default source manifest may omit CUDA and shared-library files. Runtime loading verifies receipt hashes and ABI, but receipt verification does not replace launcher input manifests.
5. Select `MaskedScheduler` explicitly and retain `pool_backend` attention/head chunking for widths >16. The private QKV launch wrapper delegates other operations to the currently installed backend.
6. Adjust validators to allow positive padded computation while requiring unchanged inactive KV/gap/position values. Report scratch padding honestly. Do not reinterpret old no-padding checks as passing unchanged.

## Required GPU evidence before adoption

- Active logits and cache reference equality for B1/B16/B32/B64 and sparse masks spanning compression boundaries, cache end boundaries, and mixed per-row lengths.
- Snapshot every inactive row, including key/value/raw/compressed KV, gap and next lengths, before capture and after repeated replays. Include inactive rows containing distinct sentinel data and retired histories.
- Reuse a graph with changed masks and new slot generations; test fresh prefill refresh, finish/release, holes, re-admission, global-B1 detachment, and independent per-path RNG.
- Verify graph capture restoration, wrong stream/thread rejection, active-capacity rejection and poisoning behavior.
- Inspect inactive attention branches for out-of-bounds access or NaNs. Masked scratch outputs are discarded, but their kernels must remain memory-safe.
- Only after numerical/lifecycle checks, run complete matched workload comparisons. Reduced launch fragmentation is a hypothesis, not a measured performance result.

## CPU verification

`PYTHONDONTWRITEBYTECODE=1 /hanv/hyh/projects/otter_parallel_20261113/speed/OTTER/.venv-bench/bin/python -B -m unittest discover -s reports/masked_pool_draft -p 'test_*.py' -v`

Five tests passed: exhaustive coverage and optimality for all 256 occupancy masks under two cost models, holes/ties, input rejection, truthful padding counters, and exact frozen-source transformation with fail-closed source drift detection. These are CPU tests only.
