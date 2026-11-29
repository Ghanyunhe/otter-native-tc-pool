# Large-batch decode operators

This isolated continuation extends the delivered native masked slot pool. The
original delivery and frozen implementations remain unchanged.

- `large_head.py`: one B32/B64 weight-sharing grid, preserving the original
  output-head dot/reduction arithmetic.
- `large_attention.py`: B1–B64 forward/combine grids; original PTX instruction
  bodies, larger row-parameter arrays, verified compiled artifacts.
- `large_projections.py`: optional BF16 Tensor Core out/w2/FFN operators, with
  FP32 accumulation and explicit BF16 epilogue boundaries.
- `large_backend.py`: scoped composition; each selected operation is restored on
  exit. Projection/FFN replacements apply only at batch 32 or 64.

The screened candidate is `wide-ffn`: large head, large attention and Tensor Core
FFN. `wide-out`, `wide-w2` and `wide-tc` failed at least one frozen numerical gate
in the initial sweep and are not accepted configurations. A passed bounded
screen is not evidence of numerical equivalence on every workload.

## Reproduction

Use the existing benchmark interpreter; do not install dependencies. CPU tests:

```sh
/hanv/hyh/projects/otter_parallel_20261113/speed/OTTER/.venv-bench/bin/python -B -m unittest discover -s large_batch_20261129/tests -v
```

From the parent project directory, all GPU experiments go through this entry
with a fresh, unique key:

```sh
/hanv/hyh/projects/otter_parallel_20261113/speed/OTTER/.venv-bench/bin/python -B large_batch_20261129/scripts/launch_large.py --key UNIQUE-LOWERCASE-KEY --mode replay --profile wide-ffn --enable-gpu
```

Modes: `primitives`, `replay`, `correctness`, `full`. Only replay accepts profile
`sweep`. Full comparisons use profiles `baseline` and `wide-ffn` with the same
`--seed-offset`; `baseline` here means the already optimized native masked slot
pool, not the older sequential scheduler. Each full arm covers all four prepared
securities, 64 independent paths and the original 5/30-minute horizons.

The entry requires an idle assigned GPU, the existing guardian/observer and the
canonical reservation ledger. Source and input hashes must stay fixed throughout
each run. Do not execute payloads or probes directly. The conservative 1800-second
reservation is retained on failure too. Preserve failed runs.

## Interpreting evidence

Primitive times cover captured operator execution. Replay times cover identical
teacher-forced token/mask sequences including input copies and enqueue gaps;
they exclude sampling, simulator work and prefill. Full task times include those
components. Tensor Core arithmetic can change sampled trajectories, so compare
event counts and throughput alongside wall time, and evaluate original IC/RankIC
with an independent-seed reference noise arm.

`large-dispatches.json` records eager/capture submissions, not graph replay counts.
The inherited sampling-isolation check is B16 and does not exercise the new FFN;
the B64 changing-mask replay separately tests the candidate arithmetic and cache
isolation. No sampling-equivalence claim follows from the B16 check.

Reports and raw evidence are stored beneath this directory. Promotion requires
repeated complete-task comparisons and an explicit assessment of the numerical
and forecast evidence; the fastest primitive alone does not select a default.
