# Workflow transport blocker and proposed recovery

The OTTER pool task is not complete. The supervisor independently verified the successful screening run's 18 windows, original source/input snapshots, guardian and observer terminals, and resource attribution. All 74 canonical ledger entries had matching terminals and no unresolved reservation. This resume launched no GPU experiments.

The first pool result was consumed and its failed delivery check preserved. A classified implementation retry was recorded. The subsequent pinned `v4-drive` exited 1 with `task exceeds content limit`, before external delegation. The transaction rolled back: pool remains pending at attempt 1, no second worker exists, and validation remains pending.

The retry's `failure_diagnosis` alone serializes to **7,340,422 bytes**, exceeding the fixed **4,194,304-byte** complete-task envelope. `engine.make_request` embeds the full check scope snapshots; `v4_transport.task_file` rejects the resulting task. A previous recovery already used plan revision 3. Neither repeating the drive nor merely increasing a revision budget removes this deterministic error.

The current release's diagnosis and supervisor-repair commands require terminal/reviewing task state. The failed dispatch leaves a pending task. There is no documented transition in this release that can compact this retry's evidence or restore its old terminal result without editing protected workflow state. No such edit was made. Original terminal evidence and checks remain in history.

## Proposed scope extension, before resuming OTTER

1. Fix the Conductor transport in an isolated candidate release. Keep the bounded task envelope; store bulky historical verification/repair evidence as immutable content-addressed artifacts with explicit verified references. Preserve complete task instructions, requirements, routes and checks in the task envelope. Do not silently truncate evidence or fabricate compact worker results.
2. Test fresh dispatch, retry diagnosis, repaired dependency handoff, hash mismatch, missing references, oversize references, rollback, and exact historical receipt preservation. Demonstrate this checkpoint can be recovered without resetting attempts, model/CPU/GPU charges, frozen requirements or accepted scientific evidence.
3. Independently review the candidate and the explicit migration/recovery procedure. Keep the old release and raw state history. Do not overwrite the global latest-release pointer as part of this OTTER recovery.
4. Bind a verified recovery only through supported release/migration entrypoints; do not patch the active immutable launcher or directly edit state JSON. Recheck quiescence and all evidence hashes before switching. Preserve current attempt and budget history and obtain a new plan review if the migration invalidates admission.
5. Resume the pool task using [the implementation brief](pool-recovery-brief.md), then complete numerical/lifecycle/full-horizon checks, three interleaved comparisons, original IC/RankIC with noise control, and final independent review. Workflow recovery is not scientific acceptance.

This extension changes the workflow infrastructure beyond the OTTER implementation scope. It has not been executed. The current workflow remains bound to its original release, with all failures intact. Machine-readable evidence and hashes are in `pool-transport-blocker.json`.
