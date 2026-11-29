"""Bounded single-launch BF16 LM heads for up to 64 independent rows.

The twelve ordered K64 dot products and final rounding match SharedHead's source
sequence. Changing the matrix tile can still change compiled arithmetic: actual
GPU byte/numerical equality and speed must be measured, not inferred from this
source. Importing the module does not initialize CUDA or compile kernels.
"""
import torch
import triton
import triton.language as tl


# Keep the search bounded. m16n256 removes Python chunk launches without
# increasing each block's row reuse; the other two reuse weights over more rows.
VARIANTS = {
    'm16n256': (16, 256, 4),
    'm32n256': (32, 256, 4),
    'm64n128': (64, 128, 8),
}


@triton.jit
def _large_head(X, W, O, B: tl.constexpr, M: tl.constexpr, N: tl.constexpr):
    col = tl.program_id(0) * N + tl.arange(0, N)
    row = tl.program_id(1) * M + tl.arange(0, M)
    acc = tl.full((M, N), 0, tl.float32)
    for step in range(12):
        inner = step * 64 + tl.arange(0, 64)
        a = tl.load(X + row[:, None] * 768 + inner[None, :], row[:, None] < B, 0)
        b = tl.load(W + col[None, :] * 768 + inner[:, None])
        acc = tl.dot(a, b, acc)
    acc = tl.inline_asm_elementwise(
        'fma.rn.f32 $0, $1, 0f3f800000, 0f00000000;', constraints='=f,f',
        args=[acc], dtype=tl.float32, is_pure=True, pack=1)
    tl.store(O + row[:, None] * 49152 + col[None, :],
             acc.to(tl.bfloat16), row[:, None] < B)


def _overlaps(left, right):
    """Only called after validating contiguous, positive-size tensor layouts."""
    a, b = left.data_ptr(), right.data_ptr()
    return a < b + right.numel() * right.element_size() and b < a + left.numel() * left.element_size()


class LargeHead:
    """Use like native16._head_rows[(192, batch)](...).

    Each Python invocation submits one kernel. CUDA Graph replays do not invoke
    this adapter, so launch records count capture/eager submissions, not replays.
    The caller owns input/output buffers; this object retains none of them.
    Install the legacy head separately for small batches if desired.
    """
    def __init__(self, variant='m32n256', observer=None):
        if variant not in VARIANTS:
            raise ValueError('unknown large-head variant')
        if observer is not None and not callable(observer):
            raise ValueError('observer must be callable')
        self.variant = variant
        self.tile_m, self.tile_n, self.warps = VARIANTS[variant]
        self.observer = observer
        self.submissions = 0
        self.submitted_rows = 0

    def __getitem__(self, grid):
        if (not isinstance(grid, tuple) or len(grid) != 2
                or type(grid[0]) is not int or grid[0] != 192
                or type(grid[1]) is not int or not 1 <= grid[1] <= 64):
            raise ValueError('large head requires original (192, batch1..64) grid')
        batch = grid[1]

        def launch(source, weight, output, *, N, num_warps, num_stages):
            if ((N, num_warps, num_stages) != (256, 4, 3)
                    or any(type(v) is not int for v in (N, num_warps, num_stages))):
                raise ValueError('native head call contract changed')
            shapes = ((batch, 768), (49152, 768), (batch, 49152))
            for tensor, shape in zip((source, weight, output), shapes, strict=True):
                if (tuple(tensor.shape) != shape or tensor.dtype != torch.bfloat16
                        or not tensor.is_cuda or not tensor.is_contiguous()
                        or tensor.device != source.device):
                    raise ValueError('large head requires contiguous same-device BF16 CUDA tensors')
            if _overlaps(output, source) or _overlaps(output, weight):
                raise ValueError('head output must not overlap input or weight storage')
            launch_grid = (49152 // self.tile_n, triton.cdiv(batch, self.tile_m))
            result = _large_head[launch_grid](source, weight, output, B=batch,
                M=self.tile_m, N=self.tile_n, num_warps=self.warps, num_stages=3)
            self.submissions += 1
            self.submitted_rows += batch
            if self.observer is not None:
                self.observer(dict(kernel='large_head', variant=self.variant,
                    batch=batch, grid=list(launch_grid), tile_m=self.tile_m,
                    tile_n=self.tile_n, num_warps=self.warps, num_stages=3,
                    submission=self.submissions, scope='eager/capture submission; not graph replay'))
            return result
        return launch

    def record(self):
        return dict(variant=self.variant, tile_m=self.tile_m, tile_n=self.tile_n,
            num_warps=self.warps, num_stages=3, submissions=self.submissions,
            submitted_rows=self.submitted_rows,
            scope='eager/capture submissions only; CUDA Graph replay counters belong to graph owner')
