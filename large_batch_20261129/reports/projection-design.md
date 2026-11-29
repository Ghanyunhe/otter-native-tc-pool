# Bounded Tensor Core projection ablation

`src/large_projections.py` provides `batch_projections(native, torch, operations, variant='m32n128', min_batch=32, dispatch_hook=None)` and a direct primitive `launch(name, tensors, batch, variant=...)` entry. Importing defines Triton kernels but does not compile or initialize CUDA. Only guarded workers may execute the primitives.

The finite configuration set is `m16n64`, `m16n128`, `m32n64`, `m32n128`. K remains64, FP32 accumulation,4 warps,3 stages. Select any explicit subset of `out`, `w2`, `ffn`; an empty set leaves dispatch native. Scoped dispatch always preserves B1 and all rows below the configured threshold. Configuration and tensor layouts fail before candidate writes; the original function is restored on nested scopes and exceptions. Output storage must not overlap input or weights.

Out uses768→768, w2 uses2048→768 and FFN uses two768→2048 projections with SiLU gating. The candidate retains linear→BF16, SiLU→BF16, multiplication→BF16 boundaries and native alpha1/+0. Unlike the earlier candidate's approximate Triton exp/div, the FFN epilogue uses CUDA libdevice exp and round-to-nearest division to match the form of frozen expf/__fdiv_rn. Tensor Core accumulation still differs from the original sixteen-chain scalar FMA reduction. This is not an exactness or tolerance-pass claim.

The dispatch hook reports Python enqueues/captures, not CUDA Graph replay counts. Each event contains operator, batch, actual launch grid and variant. Returned context metadata records the bounded configuration and threshold.

GPU evidence is outstanding: primitive correctness/performance, full-model teacher forcing and frozen numerical gates, mixed contexts and sparse/changing masks, independent RNG/lifecycle and complete-task performance. In particular, with the default minimum batch32, a B16 sparse-mask probe does not exercise these Tensor Core kernels; B32/B64 sparse cases are required. Do not widen the frozen maximum absolute logit error0.25 to admit a failed candidate.

CPU verification:8 interface tests passed without a GPU. They cover ablation and fallback routing, all four variants and partial row tiles, unsafe layouts/alias rejection before launch, restoration on failures/nested scope, hook semantics, and real CPU-tensor rejection without CUDA initialization. These tests do not compile or validate GPU arithmetic.
