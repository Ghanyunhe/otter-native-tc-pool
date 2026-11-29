# Fixed-slot pool evidence

Masked fixed-slot tiles retain each path KV address, executing inactive scratch rows without changing their persistent state. Retired sessions and stale generations are rejected.

The guarded native screen passed 1536 teacher steps over B1/B16/B32/B64 and mixed short/long contexts. Maximum absolute logit difference 0; worst NRMSE 0. All 17 lifecycle checks passed. The additional 256 changing-mask steps check every inactive tensor, position and scratch output; global singleton detach is compared with an independent reference. Sampling uses three independent CUDA streams and path generators.

Full64-path, 30-minute workload: corrected baseline 379.249s / 920815 events; pool 325.212s / 920815 events. Latency ratio 0.8575; event-throughput ratio 1.1662. Startup is reported separately; lazy captures remain inside complete-task timing. This single pair does not establish stable speedup.

The candidate remains opt-in pending repeated measurement and original IC/RankIC evaluation.

- One pool/baseline pair is screening, not proof of stable end-to-end gain.
- Four prepared securities on one trading day; no market-wide equivalence claim.
- Attention and output head retain original arithmetic in chunks of at most16.
- Allocation/admission/refresh/capture restoration and final B1 detach still copy cache bytes.
- No asynchronous CPU queue added. Capacity boundary is a controlled synthetic state.
- NVML resource peaks are sampled; allocator peaks are separately reported.
- Named historical runs omitted some compiled artifacts/metadata from their launch manifests. Frozen attention and simulator binaries are independently reconciled; this does not reconstruct original before/after bindings. See artifact_provenance for the current inventory not sealed historically.
- Masked tiles execute inactive scratch arithmetic; persistent inactive KV, gap and positions must remain bitwise unchanged.
- Physical row steps include padding work; logical row steps count only active paths. Padding is not useful throughput.
- Scheduling prices for small tiles are estimates; pool64 performance requires actual complete-task measurement.
- The earlier Triton masked screen failed the frozen maximum-absolute-error gate; its failed evidence remains archived. No tolerance was relaxed.

See pool.json for complete raw hashes, failed attempts, numerical extrema and physical/logical/padding counters.
