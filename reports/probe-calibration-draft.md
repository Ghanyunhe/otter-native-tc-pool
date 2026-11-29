# Diagnostic calibration specification (draft)

Historical unapproved draft, superseded by `numerical-contract.json` and the
measured diagnosis. Its proposed independent freeze was never an approved gate;
the supervisor froze the technical contract before candidate work under the
user's authorized scope. Independent project final review remains required.

This is a proposed specification, not an independent review or a frozen gate.
An independent reviewer must freeze its exact content and record the digest and
approval before any optimization candidate is implemented or evaluated. No GPU
values are present. Diagnostic evidence is not a full 30-minute acceptance run.

## Inputs and provenance

Fix and validate the case, prefix length, paths, seed list, warmup, repeat count,
window lengths and mode before launch. Record SHA-256 hashes of weights, model
and kernel sources, prepared input files, generation configuration and this
specification, plus GPU UUID, software versions and guardian reservation ID.
Reject mismatches, invalid or duplicate paths and existing output directories.
Use independent model and simulator generator states per path. Preserve raw
failures, input manifests and all repetitions, including adverse seeds.

## Sampler validation

For original and repair dispatch, record actual `supports` result and actual
fast/fallback branch counts, including capture and replay. Do not replace the
sampler instance method: `supports` explicitly rejects instance overrides.
Compare controlled paired logits, mask and exponential noise independently of
instrumentation; separately compare generator states after restoring identical
state, and verify distinct generators do not affect one another. Include the
outer CUDA Graph capture and repeated replay; record capture errors as failures,
not as successful fallback evidence. Record token mismatches and invalid mask
selections individually. A dispatch timing wrapper is not evidence of a kernel
executing during replay.

## Windows and timing

Use matched windows for B16, observed shrinking batches, and B1 tail. Capture
actual batch size and context length per window, migration count and bytes; do
not label synthetic shrinking as an observed workload. Use CUDA events on the
appropriate streams and synchronize endpoints. Report wall time separately from
GPU event intervals, host enqueue/control, CPU simulator/state computation,
explicit synchronization waits, prefill, warmup, graph capture and serialization.
Attribute FFN, projections, attention, vocabulary head and sample only where
instrumentation can actually observe them; unobservable categories are null.
GPU intervals, host intervals and categories may overlap and must never be summed
as exclusive cost. Report uninstrumented and instrumented matched window wall
times, their absolute and relative difference, and every repeat. Profiler failures
are retained and reported; no inferred per-kernel timing replaces missing data.

## Technical checks

Before diagnostic GPU work, require the accepted live guardian, ledger
reservation, idle GPU check, 1770-second deadline and original observer terminal.
Verify model BF16 and unchanged inputs; synchronize timing boundaries. Confirm
finite timings, valid event ordering and nonnegative counters. Repeat paired
instrumented/uninstrumented windows in alternating order, with the same frozen
inputs and restored path states. Report distributions and outliers, not just
means. A result is complete only when every required window and mode has real
records and the guardian and observer both finish normally. A missing prerequisite,
failed capture, timeout or missing record is a failure, never a measured zero.
