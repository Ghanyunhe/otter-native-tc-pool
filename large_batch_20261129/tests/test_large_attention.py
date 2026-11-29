"""CPU-only attention64 parameter, artifact and validation regressions."""
import ctypes as C
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

STAGE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(STAGE/'src'))
sys.path.insert(0,str(STAGE/'scripts'))
import large_attention as attention
import build_attention as build


class Tensor:
    def __init__(self,shape,dtype='bf16',pointer=4096,stride=768,width=2):
        self.shape=shape;self.ndim=len(shape);self.dtype=dtype
        self.device='cuda:0';self.is_cuda=True;self.requires_grad=False
        self.contiguous=True;self.pointer=pointer;self.row_stride=stride;self.width=width
    def is_contiguous(self):return self.contiguous
    def data_ptr(self):return self.pointer
    def stride(self,axis):return self.row_stride
    def element_size(self):return self.width


def layout(batch):
    return [Tensor((batch,1,16,48)),Tensor((batch,16384,1,48)),
            Tensor((batch,16384,1,48)),Tensor((batch,),'i32')]


class AttentionTests(unittest.TestCase):
    def test_import_does_not_load_torch(self):
        code='import sys;sys.path.insert(0,'+repr(str(STAGE/'src'))+');import large_attention;assert "torch" not in sys.modules'
        run=subprocess.run([sys.executable,'-B','-c',code],capture_output=True,text=True)
        self.assertEqual(run.returncode,0,run.stderr)

    def test_64_rows_are_packed_without_overrun_or_alias(self):
        calls={'forward':[],'combine':[]}
        def pack(name):
            def callback(destination,size,*arguments):
                self.assertEqual(size,464)
                values=[v.value for v in arguments if isinstance(v,C.c_void_p)]
                calls[name].append(values)
                C.memmove(destination,C.byref(C.c_uint64(values[0])),8)
                return 0
            return callback
        tensors=[Tensor((64,),pointer=0x10000*(i+1),stride=7+i,width=2 if i<7 else 4) for i in range(8)]
        f=SimpleNamespace(forward_fixed_make_params=pack('forward'))
        c=SimpleNamespace(combine_make_params=pack('combine'))
        forward,combine=attention.pack_parameters(f,c,tensors,64,48**-.5)
        self.assertEqual(C.sizeof(forward),29696)
        self.assertEqual(C.sizeof(combine),29696)
        self.assertEqual(len(calls['forward']),64)
        self.assertEqual(len(calls['combine']),64)
        for row in range(64):
            expected=[t.pointer+row*t.row_stride*t.width for t in tensors]
            self.assertEqual(calls['forward'][row],expected)
            self.assertEqual(calls['combine'][row],[expected[i] for i in (4,5,3,6)])
            self.assertEqual(C.c_uint64.from_buffer(forward,row*464).value,expected[0])
            self.assertEqual(C.c_uint64.from_buffer(combine,row*464).value,expected[4])
        for count in (0,65,True):
            with self.assertRaises(ValueError):attention.pack_parameters(f,c,tensors,count,1.0)

    def test_host_parameter_failure_stops_before_launch(self):
        tensors=[Tensor((1,)) for _ in range(8)]
        class Host:
            def forward_fixed_make_params(self,*args):return 1
            def combine_make_params(self,*args):raise AssertionError('called after failure')
        with self.assertRaisesRegex(RuntimeError,'forward parameter'):
            attention.pack_parameters(Host(),Host(),tensors,1,1.0)

    def test_layout_and_metadata_rejection(self):
        torch=SimpleNamespace(bfloat16='bf16',int32='i32')
        for batch in (1,16,32,64):
            self.assertEqual(attention.validate_layout(*layout(batch),torch),batch)
        for batch in (0,65):
            with self.assertRaises(ValueError):attention.validate_layout(*layout(batch),torch)
        mutations=[(0,'shape',(32,1,16,47)),(1,'dtype','fp32'),(2,'contiguous',False),
                   (3,'dtype','i64'),(1,'device','cuda:1'),(0,'requires_grad',True),(2,'is_cuda',False)]
        for index,key,value in mutations:
            tensors=layout(32);setattr(tensors[index],key,value)
            with self.subTest(field=key),self.assertRaises(ValueError):
                attention.validate_layout(*tensors,torch)

    def test_only_parameter_extent_changes(self):
        for name,entry in build.ENTRIES.items():
            source=build.FROZEN/'build/kernels16'/(name+'.ptx')
            original=source.read_text();expanded=build.expand_parameters(original,entry)
            self.assertEqual(expanded.split('\n{',1)[1],original.split('\n{',1)[1])
            self.assertEqual(expanded.replace('[29696]','[7424]'),original)
            for changed in (original.replace('[7424]','[7423]'),original.replace('%ctaid.z','%ctaid.x')):
                with self.assertRaises(ValueError):build.expand_parameters(changed,entry)

    def test_build_receipt_and_corrupt_binary_rejected(self):
        self.assertEqual(attention.verified_build()['parameter_bytes'],29696)
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp)/'attention64'
            shutil.copytree(attention.BUILD,directory)
            binary=directory/'combine.cubin'
            binary.write_bytes(binary.read_bytes()+b'corruption')
            with self.assertRaisesRegex(ValueError,'artifact mismatch'):
                attention.verified_build(directory)


if __name__=='__main__':unittest.main()
