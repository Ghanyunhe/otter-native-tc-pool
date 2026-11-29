"""CPU-only contract checks; fake CUDA tensors never run GPU kernels."""
import math
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import large_head


class Tensor:
    def __init__(self, shape, ptr, *, dtype=torch.bfloat16, cuda=True, contiguous=True, device='cuda:0'):
        self.shape, self.ptr, self.dtype = shape, ptr, dtype
        self.is_cuda, self.contiguous, self.device = cuda, contiguous, device
    def data_ptr(self): return self.ptr
    def numel(self): return math.prod(self.shape)
    def element_size(self): return 2
    def is_contiguous(self): return self.contiguous


def tensors(batch):
    return Tensor((batch,768), 1_000), Tensor((49152,768), 1_000_000), Tensor((batch,49152), 100_000_000)


class Kernel:
    def __init__(self, error=None):
        self.calls=[]
        self.error=error
    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            if self.error:
                raise self.error
            self.calls.append((grid,args,kwargs))
            return 'submitted'
        return launch


class HeadTests(unittest.TestCase):
    def call(self, head, batch, values=None, **kwargs):
        options=dict(N=256,num_warps=4,num_stages=3)
        options.update(kwargs)
        return head[(192,batch)](*(values or tensors(batch)),**options)

    def test_single_launch_covers_full_batch_and_tail_for_each_variant(self):
        for variant,(m,n,w) in large_head.VARIANTS.items():
            kernel=Kernel(); observations=[]
            head=large_head.LargeHead(variant,observer=observations.append)
            with patch.object(large_head,'_large_head',kernel):
                for batch in (1,15,16,17,31,32,33,63,64):
                    self.assertEqual(self.call(head,batch),'submitted')
                    grid,_,args=kernel.calls[-1]
                    self.assertEqual(grid,(49152//n,math.ceil(batch/m)))
                    self.assertEqual(args,dict(B=batch,M=m,N=n,num_warps=w,num_stages=3))
                    self.assertEqual(observations[-1]['batch'],batch)
            self.assertEqual(len(kernel.calls),9)
            self.assertEqual(head.record()['submissions'],9)
            self.assertEqual(head.record()['submitted_rows'],sum((1,15,16,17,31,32,33,63,64)))

    def test_invalid_grid_or_variant_rejected(self):
        with self.assertRaises(ValueError):large_head.LargeHead('unbounded')
        with self.assertRaises(ValueError):large_head.LargeHead(observer=object())
        head=large_head.LargeHead()
        for grid in ((192,0),(192,65),(192,True),(191,32),(192.0,32),[192,32],(192,32,1)):
            with self.subTest(grid=grid),self.assertRaises(ValueError):head[grid]

    def test_invalid_layout_and_call_reject_before_submission(self):
        kernel=Kernel();head=large_head.LargeHead()
        with patch.object(large_head,'_large_head',kernel):
            for index,changes in [(0,dict(shape=(32,769))), (1,dict(dtype=torch.float32)),
                    (2,dict(cuda=False)), (0,dict(contiguous=False)),(1,dict(device='cuda:1'))]:
                values=list(tensors(32));old=values[index]
                values[index]=Tensor(changes.pop('shape',old.shape),old.ptr,**changes)
                with self.assertRaises(ValueError):self.call(head,32,values)
            for changes in (dict(N=128),dict(num_warps=8),dict(num_stages=2),dict(num_stages=3.0)):
                with self.assertRaises(ValueError):self.call(head,32,**changes)
        self.assertFalse(kernel.calls)
        self.assertEqual(head.record()['submissions'],0)

    def test_output_alias_rejected_before_launch(self):
        kernel=Kernel();head=large_head.LargeHead()
        with patch.object(large_head,'_large_head',kernel):
            for index in (0,1):
                values=list(tensors(64));values[2].ptr=values[index].ptr+2
                with self.assertRaisesRegex(ValueError,'overlap'):self.call(head,64,values)
        self.assertFalse(kernel.calls)

    def test_instances_keep_distinct_output_and_submission_records(self):
        kernel=Kernel();a=large_head.LargeHead();b=large_head.LargeHead()
        va=list(tensors(32));vb=list(tensors(32));vb[2].ptr+=10_000_000
        with patch.object(large_head,'_large_head',kernel):
            self.call(a,32,va);self.call(b,32,vb);self.call(a,32,va)
        self.assertIs(kernel.calls[0][1][2],va[2])
        self.assertIs(kernel.calls[1][1][2],vb[2])
        self.assertEqual((a.submissions,b.submissions),(2,1))
        self.assertFalse(any(isinstance(v,Tensor) for v in vars(a).values()))

    def test_failed_submission_is_not_recorded(self):
        observations=[];head=large_head.LargeHead(observer=observations.append)
        with patch.object(large_head,'_large_head',Kernel(RuntimeError('launch failed'))):
            with self.assertRaisesRegex(RuntimeError,'launch failed'):self.call(head,64)
        self.assertEqual(head.submissions,0)
        self.assertFalse(observations)

    def test_import_does_not_initialize_cuda(self):
        code=f"import sys;sys.path.insert(0,{str(ROOT/'src')!r});import torch;import large_head;assert not torch.cuda.is_initialized()"
        result=subprocess.run([sys.executable,'-B','-c',code],capture_output=True,text=True,timeout=30)
        self.assertEqual(result.returncode,0,result.stderr)


if __name__=='__main__':unittest.main()
