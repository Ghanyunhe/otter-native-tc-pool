# GitHub repository scope

This repository contains the OTTER implementation from `native_tc_pool_20261129`:
source code, launch/evaluation scripts, CPU tests, requirements, reports, and the
lightweight review ZIP in `exports/`. Start with `README.md` and
`reports/final.md`. The ZIP is a dated review snapshot; working-tree files may
include subsequent updates.

`large_batch_20261129/` is a separate experimental continuation. Its results and
baseline definition must be read independently from the accepted parent
project; parent-project approval does not automatically approve the continuation.

The following remain on the original machine and are deliberately ignored:

- Full trajectories, raw experiment directories and tensor snapshots.
- Generated GPU builds, JIT caches, model weights and local Python environments.
- Historical workflow runtime state and orchestration state.
- The large review/evidence ZIPs; only the lightweight code review ZIP is tracked.

Reports retain their original evidence paths and hashes. Those paths are not a
claim that the underlying raw files are present in Git. GPU reproduction and
full evidence verification require the original environment or an explicit
mapping of its frozen dependencies and datasets. The review ZIP's
`verify_archive.py` checks package integrity only.

No model, input, scientific source file, or existing accepted report was changed
as part of the GitHub upload. Repository visibility is private at creation.
