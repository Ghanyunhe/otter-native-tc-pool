# Large-batch LM head candidate

`src/large_head.py` provides `LargeHead(variant='m32n256', observer=None)`. It accepts the unchanged native call shape:

```python
head[(192, batch)](source, model.lm_head.weight, output,
                   N=256, num_warps=4, num_stages=3)
```

Supported batch sizes are 1 through64, with masked tail rows. The caller owns all tensors; the adapter stores no tensor references and rejects output overlap with source or weights. Install the original `SharedHead` for small batches if their existing performance must be preserved; this adapter has no automatic fallback.

Only three configurations are exposed:

| Variant | M tile | N tile | Warps | Purpose |
| --- | ---: | ---: | ---: | --- |
| m16n256 |16|256|4|One launch replacing the separate B16 launches; same row reuse per block|
| m32n256 |32|256|4|Twofold row reuse of each weight tile relative to B16|
| m64n128 |64|128|8|Fourfold row reuse with a narrower output tile|

The source retains the twelve ordered K64 dot products, FP32 accumulator, explicit final FMA and BF16 conversion used by frozen `SharedHead`. A changed tile/layout can still change generated arithmetic. No GPU exactness or speed claim follows from source similarity.

The optional observer is called after a successful eager/capture submission and receives variant, batch, grid and tile parameters. `record()` counters describe submissions, **not CUDA Graph replay counts**. Replays must be counted by the graph owner.

Seven CPU tests pass, including invalid layout/call rejection before submission, full batch and tail coverage, alias rejection, independent output ownership and import without CUDA initialization. No GPU work was launched by this implementation task.

The parent's guarded probe should compare real-weight primitives and real model logits/caches against B16-chunked reference, inspect BF16 Tensor Core PTX, then compare fixed-token graph replays with identical batches and positions. A configuration is only a candidate until those checks and complete workload measurements pass.
