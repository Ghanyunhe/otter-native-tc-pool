"""CPU contract tests only; no kernel compile, numerical or GPU claims."""
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
import large_projections as candidate


TORCH = SimpleNamespace(bfloat16='bf16')


class Tensor:
    next_address = 0x10000000

    def __init__(self, shape, *, dtype='bf16', device='cuda:0', cuda=True, contiguous=True):
        self.shape, self.dtype, self.device = tuple(shape), dtype, device
        self.is_cuda, self.contiguous = cuda, contiguous
        self.address = Tensor.next_address
        Tensor.next_address += 0x1000000

    def is_contiguous(self):
        return self.contiguous

    def data_ptr(self):
        return self.address

    def numel(self):
        return math.prod(self.shape)

    def element_size(self):
        return 2


def tensors(name='out', batch=32):
    k, n = candidate.SHAPES[name]
    result = [Tensor((batch, 1, k)), Tensor((n, k))]
    if name == 'ffn':
        result.append(Tensor((n, k)))
    return result+[Tensor((batch, 1, n))]


class ProjectionContracts(unittest.TestCase):
    def test_scoped_operation_ablation_and_native_tail(self):
        native_calls, observed = [], []
        native = SimpleNamespace(launch=lambda *args: native_calls.append(args))
        original = native.launch
        with patch.object(candidate, '_enqueue', return_value='candidate result') as enqueue:
            with candidate.batch_projections(native, TORCH, ('out',), dispatch_hook=observed.append) as spec:
                self.assertEqual(spec['operations'], ['out'])
                self.assertEqual(native.launch('out', tensors(), 32), 'candidate result')
                native.launch('out', ('opaque native B1 input',), 1)
                native.launch('out', ('opaque native B16 input',), 16)
                native.launch('w2', ('unselected operator',), 64)
                native.launch('qkv', ('cache operation',), 64, 16384)
            self.assertIs(native.launch, original)
            enqueue.assert_called_once()
        self.assertEqual([call[0] for call in native_calls], ['out', 'out', 'w2', 'qkv'])
        self.assertEqual(observed, [dict(kernel='large_tc_out', batch=32,
                                        grid=[1, 6], variant='m32n128')])

    def test_empty_ablation_restores_without_candidate_dispatch(self):
        native = SimpleNamespace(launch=lambda *args: 'native')
        original = native.launch
        with patch.object(candidate, '_enqueue') as enqueue:
            with candidate.batch_projections(native, TORCH, ()):
                self.assertEqual(native.launch('ffn', (), 64), 'native')
            enqueue.assert_not_called()
        self.assertIs(native.launch, original)

    def test_unsupported_configuration_never_changes_dispatch(self):
        native = SimpleNamespace(launch=lambda *args: None)
        original = native.launch
        invalid = [dict(variant='autotune'), dict(operations='out'),
                   dict(operations=('out', 'out')), dict(operations=('qkv',)),
                   *[dict(min_batch=value) for value in (True, 1, 0, 65, 32.0)],
                   dict(dispatch_hook=1)]
        for options in invalid:
            with self.subTest(options=options), self.assertRaises(ValueError):
                with candidate.batch_projections(native, TORCH, **options):
                    self.fail('invalid configuration entered')
            self.assertIs(native.launch, original)

    def test_all_bounded_variants_support_full_and_partial_row_tiles(self):
        # No GPU arithmetic here: public layout and ablation selection only.
        with patch.object(candidate, '_enqueue') as enqueue:
            for variant in ('m16n64', 'm16n128', 'm32n64', 'm32n128'):
                for name in ('out', 'w2', 'ffn'):
                    for batch in (32, 33, 64):
                        candidate.launch(name, tensors(name, batch), batch,
                                         variant=variant, torch_module=TORCH)
            self.assertEqual(enqueue.call_count, 36)

    def test_invalid_layout_rejected_before_kernel(self):
        cases = []
        value = tensors(); value[0].shape = (32, 2, 768); cases.append(value)
        value = tensors(); value[1].shape = (767, 768); cases.append(value)
        value = tensors(); value[-1].shape = (32, 768); cases.append(value)
        for field, replacement in [('dtype','float32'), ('device','cuda:1'),
                                   ('is_cuda',False), ('contiguous',False)]:
            value=tensors(); setattr(value[1],field,replacement); cases.append(value)
        value=tensors(); value[-1].address=value[0].address; cases.append(value)
        value=tensors(); value[-1].address=value[1].address+2; cases.append(value)
        cases.append(tensors()[:-1])
        with patch.object(candidate, '_enqueue') as enqueue:
            for index, value in enumerate(cases):
                with self.subTest(case=index), self.assertRaises(ValueError):
                    candidate.launch('out', value, 32, torch_module=TORCH)
            value=tensors('ffn'); value[2].shape=(2048, 767)
            with self.assertRaises(ValueError):
                candidate.launch('ffn', value, 32, torch_module=TORCH)
            for batch in (True, 0, 1, 65, 32.0):
                with self.subTest(batch=batch), self.assertRaises(ValueError):
                    candidate.launch('out', tensors(), batch, torch_module=TORCH)
            enqueue.assert_not_called()

    def test_scope_restored_on_kernel_failure_and_nested_exit(self):
        native=SimpleNamespace(launch=lambda *args: None)
        original=native.launch
        with candidate.batch_projections(native, TORCH, ('out',)):
            outer=native.launch
            with self.assertRaisesRegex(RuntimeError, 'kernel failed'):
                with candidate.batch_projections(native, TORCH, ('w2',)):
                    with patch.object(candidate, '_enqueue', side_effect=RuntimeError('kernel failed')):
                        native.launch('w2', tensors('w2'), 32)
            self.assertIs(native.launch, outer)
        self.assertIs(native.launch, original)

    def test_capacity_rejected_and_hook_not_called_on_kernel_failure(self):
        hook=[]
        native=SimpleNamespace(launch=lambda *args: None)
        with candidate.batch_projections(native, TORCH, ('out',), dispatch_hook=hook.append):
            with patch.object(candidate, '_enqueue') as enqueue:
                with self.assertRaises(ValueError):
                    native.launch('out', tensors(), 32, 16384)
                enqueue.assert_not_called()
            with patch.object(candidate, '_enqueue', side_effect=RuntimeError('kernel failed')):
                with self.assertRaises(RuntimeError):
                    native.launch('out', tensors(), 32)
        self.assertEqual(hook, [])

    def test_actual_cpu_tensors_never_reach_kernel_or_initialize_cuda(self):
        import torch
        initialized = torch.cuda.is_initialized()
        x=torch.zeros((32,1,768),dtype=torch.bfloat16)
        w=torch.zeros((768,768),dtype=torch.bfloat16)
        out=torch.full_like(x, 7)
        with patch.object(candidate, '_enqueue') as enqueue:
            with self.assertRaisesRegex(ValueError, 'CUDA'):
                candidate.launch('out', (x,w,out),32,torch_module=torch)
            enqueue.assert_not_called()
        self.assertTrue(torch.equal(out, torch.full_like(out,7)))
        self.assertEqual(torch.cuda.is_initialized(), initialized)


if __name__ == '__main__':
    unittest.main()
