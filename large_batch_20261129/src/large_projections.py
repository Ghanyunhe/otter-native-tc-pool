"""Bounded BF16 Tensor Core ablations; importing never compiles or launches CUDA.

Only out/w2/FFN are candidates. The reduction uses BF16 dot products with FP32
accumulation, so it is not the frozen kernel's sixteen-chain FMA arithmetic.
The original numerical contract remains mandatory even when a primitive passes.
"""
from contextlib import contextmanager

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


VARIANTS = {
    'm16n64': (16, 64),
    'm16n128': (16, 128),
    'm32n64': (32, 64),
    'm32n128': (32, 128),
}
OPERATIONS = ('out', 'w2', 'ffn')
SHAPES = {'out': (768, 768), 'w2': (2048, 768), 'ffn': (768, 2048)}


def variant_metadata(variant='m32n128'):
    if not isinstance(variant, str) or variant not in VARIANTS:
        raise ValueError('unknown bounded Tensor Core variant')
    block_m, block_n = VARIANTS[variant]
    return dict(name=variant, block_m=block_m, block_n=block_n, block_k=64,
                num_warps=4, num_stages=3, input_output='bfloat16',
                accumulation='float32 Tensor Core',
                ffn_epilogue='linear BF16 -> libdevice exp/rn division -> SiLU BF16 -> product BF16')


@triton.jit
def _projection(X, W, O, M: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
                BM: tl.constexpr, BN: tl.constexpr):
    rows = tl.program_id(0)*BM + tl.arange(0, BM)
    cols = tl.program_id(1)*BN + tl.arange(0, BN)
    kk = tl.arange(0, 64)
    acc = tl.full((BM, BN), 0, tl.float32)
    for start in range(tl.cdiv(K, 64)):
        k = start*64 + kk
        x = tl.load(X + rows[:, None]*K + k[None, :],
                    (rows[:, None] < M) & (k[None, :] < K), 0)
        weight = tl.load(W + cols[None, :]*K + k[:, None],
                         (cols[None, :] < N) & (k[:, None] < K), 0)
        acc = tl.dot(x, weight, acc)
    acc = tl.inline_asm_elementwise(
        'fma.rn.f32 $0, $1, 0f3f800000, 0f00000000;', constraints='=f,f',
        args=[acc], dtype=tl.float32, is_pure=True, pack=1)
    tl.store(O + rows[:, None]*N + cols[None, :], acc.to(tl.bfloat16),
             (rows[:, None] < M) & (cols[None, :] < N))


@triton.jit
def _feed_forward(X, W1, W3, O, M: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    rows = tl.program_id(0)*BM + tl.arange(0, BM)
    cols = tl.program_id(1)*BN + tl.arange(0, BN)
    kk = tl.arange(0, 64)
    first = tl.full((BM, BN), 0, tl.float32)
    third = tl.full((BM, BN), 0, tl.float32)
    for start in range(12):
        k = start*64 + kk
        x = tl.load(X + rows[:, None]*768 + k[None, :], rows[:, None] < M, 0)
        w1 = tl.load(W1 + cols[None, :]*768 + k[:, None])
        w3 = tl.load(W3 + cols[None, :]*768 + k[:, None])
        first = tl.dot(x, w1, first)
        third = tl.dot(x, w3, third)
    first = tl.inline_asm_elementwise(
        'fma.rn.f32 $0, $1, 0f3f800000, 0f00000000;', constraints='=f,f',
        args=[first], dtype=tl.float32, is_pure=True, pack=1)
    third = tl.inline_asm_elementwise(
        'fma.rn.f32 $0, $1, 0f3f800000, 0f00000000;', constraints='=f,f',
        args=[third], dtype=tl.float32, is_pure=True, pack=1)
    first = first.to(tl.bfloat16).to(tl.float32)
    third = third.to(tl.bfloat16).to(tl.float32)
    # Frozen CUDA uses expf and __fdiv_rn, not approximate exp2/reciprocal.
    denominator = 1.0 + libdevice.exp(-first)
    silu = tl.div_rn(first, denominator).to(tl.bfloat16).to(tl.float32)
    tl.store(O + rows[:, None]*2048 + cols[None, :],
             (silu*third).to(tl.bfloat16), rows[:, None] < M)


def validate_layout(name, tensors, batch, torch, capacity=None):
    """Reject unsafe public calls before any kernel launch or output mutation."""
    if name not in SHAPES or type(batch) is not int or not 2 <= batch <= 64:
        raise ValueError('candidate requires a supported operator and batch2..64')
    if capacity is not None or len(tensors) != (4 if name == 'ffn' else 3):
        raise ValueError('invalid projection tensor count/capacity')
    x, weight, output = tensors[0], tensors[1], tensors[-1]
    k, n = SHAPES[name]
    if (tuple(x.shape) not in ((batch, k), (batch, 1, k))
            or tuple(output.shape) != (*x.shape[:-1], n)
            or tuple(weight.shape) != (n, k)
            or (name == 'ffn' and tuple(tensors[2].shape) != (n, k))):
        raise ValueError('projection shape must contain exactly one token per path')
    if any(t.dtype != torch.bfloat16 or not t.is_cuda or not t.is_contiguous()
           or t.device != x.device for t in tensors):
        raise ValueError('projection requires contiguous BF16 tensors on the same CUDA device')
    out_start = output.data_ptr()
    out_end = out_start + output.numel()*output.element_size()
    if any(max(out_start, t.data_ptr()) < min(out_end, t.data_ptr()+t.numel()*t.element_size())
           for t in tensors[:-1]):
        raise ValueError('projection output must not overlap inputs or weights')


def _enqueue(name, tensors, batch, metadata):
    bm, bn = metadata['block_m'], metadata['block_n']
    k, n = SHAPES[name]
    grid = (triton.cdiv(batch, bm), triton.cdiv(n, bn))
    if name == 'ffn':
        return _feed_forward[grid](*tensors, M=batch, BM=bm, BN=bn,
                                  num_warps=4, num_stages=3, enable_fp_fusion=False)
    return _projection[grid](*tensors, M=batch, K=k, N=n, BM=bm, BN=bn,
                            num_warps=4, num_stages=3, enable_fp_fusion=False)


def launch(name, tensors, batch, *, variant='m32n128', dispatch_hook=None, torch_module=None):
    """Direct primitive entry; caller must be inside the guarded inference worker."""
    metadata = variant_metadata(variant)
    if torch_module is None:
        import torch as torch_module
    if dispatch_hook is not None and not callable(dispatch_hook):
        raise ValueError('dispatch hook must be callable')
    validate_layout(name, tensors, batch, torch_module)
    result = _enqueue(name, tensors, batch, metadata)
    if dispatch_hook is not None:
        dispatch_hook(dict(kernel='large_tc_'+name, batch=batch,
                           grid=[triton.cdiv(batch, metadata['block_m']),
                                 triton.cdiv(SHAPES[name][1], metadata['block_n'])],
                           variant=variant))
    return result


@contextmanager
def batch_projections(native, torch, operations=OPERATIONS, *, variant='m32n128',
                      min_batch=32, dispatch_hook=None):
    """Scoped ablation; unselected ops and all batches below threshold are native.

    The hook records Python kernel enqueues/captures, not CUDA Graph replays.
    Install only in the single owner thread before capture, like the old adapter.
    """
    metadata = variant_metadata(variant)
    if isinstance(operations, str):
        raise ValueError('operations must be an explicit collection, not a string')
    operations = tuple(operations)
    if (any(op not in OPERATIONS for op in operations)
            or len(set(operations)) != len(operations)):
        raise ValueError('unsupported or duplicate projection operation')
    if type(min_batch) is not int or not 2 <= min_batch <= 64:
        raise ValueError('minimum candidate batch must be in2..64; B1 stays native')
    if dispatch_hook is not None and not callable(dispatch_hook):
        raise ValueError('dispatch hook must be callable')
    selected = tuple(op for op in OPERATIONS if op in operations)
    original = native.launch

    def scoped_launch(name, tensors, batch, capacity=None):
        if name not in selected:
            return original(name, tensors, batch, capacity)
        if type(batch) is not int or not 1 <= batch <= 64:
            raise ValueError('path batch must be an integer in1..64')
        if batch < min_batch:
            return original(name, tensors, batch, capacity)
        if capacity is not None:
            raise ValueError('projection does not accept a cache capacity')
        return launch(name, tensors, batch, variant=variant,
                      dispatch_hook=dispatch_hook, torch_module=torch)

    native.launch = scoped_launch
    try:
        yield dict(variant=metadata, operations=list(selected), min_batch=min_batch,
                   b1='unchanged native', dispatch_scope='Python kernel enqueue/capture only')
    finally:
        native.launch = original
