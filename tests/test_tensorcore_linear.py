import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from tensorcore_linear import batch_projections


class ProjectionTests(unittest.TestCase):
    def test_projection_and_fallback(self):
        calls = []
        native = SimpleNamespace(launch=lambda *args: calls.append(args))
        original = native.launch
        x = torch.tensor([[[1, 2]], [[3, 4]]], dtype=torch.bfloat16)
        weight = torch.tensor([[1, 0], [0, 2]], dtype=torch.bfloat16)
        out = torch.empty_like(x)
        with batch_projections(native, torch):
            native.launch('out', (x, weight, out), 2)
            self.assertTrue(torch.equal(out, torch.tensor([[[1, 4]], [[3, 8]]], dtype=torch.bfloat16)))
            native.launch('qkv', (), 2, 16384)
            native.launch('out', (x[:1], weight, out[:1]), 1)
            with self.assertRaises(ValueError):
                native.launch('w2', (x.float(), weight, out), 2)
            with self.assertRaises(ValueError):
                native.launch('w2', (x, weight[:1], out), 2)
        self.assertIs(native.launch, original)
        self.assertEqual([c[0] for c in calls], ['qkv', 'out'])

    def test_restores_on_error(self):
        native = SimpleNamespace(launch=lambda *args: None)
        original = native.launch
        with self.assertRaisesRegex(RuntimeError, 'failure'):
            with batch_projections(native, torch):
                raise RuntimeError('failure')
        self.assertIs(native.launch, original)

    def test_triton_keeps_b1_and_rejects_cpu_before_kernel_import(self):
        calls=[]
        native=SimpleNamespace(launch=lambda *args:calls.append(args))
        original=native.launch
        with self.assertRaises(ValueError):
            with batch_projections(native,torch,'unknown'):
                pass
        self.assertIs(native.launch,original)
        with batch_projections(native,torch,'triton'):
            native.launch('ffn',(),1)
            x=torch.ones((8,1,2),dtype=torch.bfloat16)
            with self.assertRaisesRegex(ValueError,'CUDA'):
                native.launch('out',(x,torch.eye(2,dtype=torch.bfloat16),torch.empty_like(x)),8)
        self.assertIs(native.launch,original)
        self.assertEqual(len(calls),1)
