"""Opt-in BF16 batch projections; all other native operations remain unchanged."""
from contextlib import contextmanager


@contextmanager
def batch_projections(native, torch, backend='torch'):
    """Install only inside an isolated worker before capturing its Graphs."""
    if backend not in ('torch','triton'):
        raise ValueError('unknown linear backend')
    original = native.launch

    def launch(name, tensors, batch, capacity=None):
        operations = ('out','w2','ffn') if backend == 'triton' else ('out','w2')
        if name not in operations or batch < 2:
            return original(name, tensors, batch, capacity)
        if backend == 'triton' and batch < (4 if name == 'ffn' else 8):
            return original(name,tensors,batch,capacity)
        x, weight, output = tensors[0], tensors[1], tensors[-1]
        if capacity is not None or any(t.dtype != torch.bfloat16 for t in tensors):
            raise ValueError('batch projection requires BF16 tensors and no capacity')
        if x.shape[:-1] != output.shape[:-1] or x.shape[0] != batch:
            raise ValueError('batch projection row shape mismatch')
        if weight.ndim != 2 or weight.shape != (output.shape[-1], x.shape[-1]):
            raise ValueError('batch projection weight shape mismatch')
        if backend == 'triton':
            if not all(t.is_cuda and t.is_contiguous() and t.device==x.device for t in tensors):
                raise ValueError('Triton projections require contiguous same-device CUDA tensors')
            if name == 'ffn' and (len(tensors)!=4 or tensors[2].shape!=weight.shape or weight.shape!=(2048,768)):
                raise ValueError('FFN shape mismatch')
            from tensorcore_kernels import launch as tensorcore_launch
            return tensorcore_launch(name,tensors,batch)
        output.copy_(torch.nn.functional.linear(x, weight))

    native.launch = launch
    try:
        yield
    finally:
        native.launch = original
