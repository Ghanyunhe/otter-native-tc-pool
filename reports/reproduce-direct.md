# Direct execution reproduction

Run commands from `native_tc_pool_20261129`. All GPU commands use the original canonical guardian, exclusive idle check, observer and fixed GPU UUID. Use a new run key each time; failed attempts are preserved. No Conductor is required.

```bash
./repro.sh --cpu
./repro.sh --pool-screen my-masked-native-screen
./repro.sh --baseline-full my-baseline-s0 0
./repro.sh --pool-full my-masked-s0 0
./repro.sh --pool-full my-masked-s100 100
./repro.sh --baseline-full my-baseline-s100 100
./repro.sh --baseline-full my-baseline-s200 200
./repro.sh --pool-full my-masked-s200 200
```

The default command performs read-only evidence validation and CPU tests. Explicit GPU modes execute complete four-security, 64-path tasks at the original 5-minute and 30-minute horizons. Warmup and serialization are separate; lazy pool graph captures, admissions, refreshes, final B1 handling and final observations are included in measured task time. GPU charge remains the full1800-second reservation per invocation.

The tile cost table is a scheduling heuristic: widths16/32/64 were seeded from an earlier Triton projection proxy, not directly calibrated to the selected native backend; small widths are estimates. Performance claims rely on complete native measurements, not those costs.

The current tested pool uses original BF16 arithmetic with masked QKV stores. Inactive rows may execute scratch arithmetic; their persistent KV/gap/position values must remain bitwise unchanged. The earlier Tensor Core masked combination exceeded the frozen numerical gate and is not the tested default for these commands.

The compiled local binary and generated CUDA source are hash-bound in `raw/.masked-build/build.json` and both guarded manifests. To build in a fresh copy without an existing binary:

```bash
/hanv/hyh/projects/otter_parallel_20261113/speed/OTTER/.venv-bench/bin/python -B scripts/build_masked_qkv.py --root "$PWD" --compile
```

The builder refuses to overwrite an existing binary. Existing frozen siblings and original model weights remain read-only. Keep `PYTHONDONTWRITEBYTECODE=1` when running Python commands directly.

Original IC/RankIC evaluation uses the frozen evaluation definitions and float32-aligned archived truth labels. Supply arm subdirectories (`.../baseline` and `.../pool`), and use a disjoint-seed baseline for noise:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 /hanv/hyh/projects/otter_parallel_20261113/speed/OTTER/.venv-bench/bin/python -B scripts/evaluate_results.py --baseline raw/my-baseline-s0/baseline --candidate raw/my-masked-s0/pool --noise-reference raw/my-baseline-s100/baseline --output reports/my-ic-results.json
```

Four securities on one date cannot establish market-wide equivalence or an across-day ICIR. Negative performance and failed numerical screens remain part of the result.
