"""One forward/combine grid for B1..B64; frozen per-row attention arithmetic.

Importing this module never imports Torch or initializes CUDA. The caller must
install attention before Graph capture; existing Graphs keep their own kernels.
"""
import ctypes as C
import hashlib
import json
import math
from pathlib import Path

BUILD = Path(__file__).resolve().parents[1]/'build/attention64'
MAX_BATCH = 64
ROW_BYTES = 464
PARAMETER_BYTES = MAX_BATCH*ROW_BYTES
_BACKENDS = {}
OBSERVER = None
DISPATCHES = None


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verified_build(directory=BUILD):
    directory=Path(directory)
    record=json.loads((directory/'build.json').read_text())
    if (record.get('status') != 'compiled' or record.get('gpu_execution') is not False
            or record.get('max_batch') != MAX_BATCH or record.get('row_parameter_bytes') != ROW_BYTES
            or record.get('parameter_bytes') != PARAMETER_BYTES
            or record.get('flags') != ['-arch=sm_80','-O3','--fmad=true','-v']
            or set(record.get('records',{})) != {'forward','combine'}
            or digest(record['frozen_manifest']) != record['frozen_manifest_sha256']):
        raise ValueError('invalid attention64 build receipt')
    for name,entry in record['records'].items():
        if (entry['returncode'] != 0 or entry.get('arithmetic_change') is not False
                or entry['entry'] != {'forward':'forward_fixed_rows','combine':'combine_exact_fixed_rows'}[name]
                or entry['dynamic_shared'] != (73728 if name=='forward' else 0)
                or digest(entry['frozen_source']) != entry['frozen_sha256']
                or digest(directory/(name+'.ptx')) != entry['ptx_sha256']
                or digest(directory/(name+'.cubin')) != entry['cubin_sha256']):
            raise ValueError('attention64 artifact mismatch: '+name)
        body=(directory/(name+'.ptx')).read_text().split('\n{',1)[1]
        if hashlib.sha256(body.encode()).hexdigest() != entry['instruction_body_sha256']:
            raise ValueError('attention64 instruction body changed')
    return record


def validate_layout(q,k,v,lengths,torch):
    if q.ndim != 4:
        raise ValueError('attention64 query layout mismatch')
    batch=q.shape[0]
    if (type(batch) is not int or not 1 <= batch <= MAX_BATCH
            or q.shape != (batch,1,16,48) or k.shape != (batch,16384,1,48) or v.shape != k.shape
            or lengths.shape != (batch,) or lengths.dtype != torch.int32
            or any(t.dtype != torch.bfloat16 for t in (q,k,v))
            or any(not t.is_cuda or not t.is_contiguous() or t.device != q.device or t.requires_grad
                   for t in (q,k,v,lengths))):
        raise ValueError('attention64 requires contiguous same-device frozen BF16 cache layouts')
    return batch


def pack_parameters(forward_host, combine_host, tensors, batch, scale):
    """CPU-only packaging; kernels receive all rows in one parameter block."""
    if type(batch) is not int or not 1 <= batch <= MAX_BATCH:
        raise ValueError('attention64 batch outside parameter capacity')
    if not math.isfinite(scale):
        raise ValueError('nonfinite attention scale')
    q,k,v,out,po,pl,lse,lengths=tensors
    forward=C.create_string_buffer(PARAMETER_BYTES)
    combine=C.create_string_buffer(PARAMETER_BYTES)
    for row in range(batch):
        address=lambda t: C.c_void_p(t.data_ptr()+row*t.stride(0)*t.element_size())
        code=forward_host.forward_fixed_make_params(C.byref(forward,row*ROW_BYTES),ROW_BYTES,
            *[address(t) for t in (q,k,v,out,po,pl,lse,lengths)],C.c_float(scale))
        if code:
            raise RuntimeError('attention64 forward parameter construction failed')
        code=combine_host.combine_make_params(C.byref(combine,row*ROW_BYTES),ROW_BYTES,
            *[address(t) for t in (po,pl,out,lse)])
        if code:
            raise RuntimeError('attention64 combine parameter construction failed')
    return forward,combine


class Backend:
    def __init__(self,device):
        from joint_binning import decode_flash_forward_fixed as frozen_forward
        from joint_binning import decode_flash_combine_exact as frozen_combine
        self.meta=verified_build()
        self.forward=frozen_forward.prepare(device)
        self.combine=frozen_combine.prepare(device)
        self.driver=self.forward.driver
        self.modules={}
        self.functions={}
        for name,record in self.meta['records'].items():
            module=C.c_void_p(); function=C.c_void_p()
            self.forward.check(self.driver.cuModuleLoad(C.byref(module),str(BUILD/(name+'.cubin')).encode()))
            self.forward.check(self.driver.cuModuleGetFunction(C.byref(function),module,record['entry'].encode()))
            if record['dynamic_shared']:
                self.forward.check(self.driver.cuFuncSetAttribute(function,8,record['dynamic_shared']))
            self.modules[name]=module
            self.functions[name]=function

    def launch(self,name,params,batch,device):
        import torch
        args=(C.c_void_p*1)(C.cast(params,C.c_void_p))
        grid=(1,13,batch) if name=='forward' else (8,1,batch)
        self.forward.check(self.driver.cuLaunchKernel(self.functions[name],*grid,
            128 if name=='forward' else 32,1,1,self.meta['records'][name]['dynamic_shared'],
            C.c_void_p(torch.cuda.current_stream(device).cuda_stream),args,None))
        if DISPATCHES is not None:
            DISPATCHES.append(dict(kernel='attention64_'+name,batch=batch,grid=list(grid),
                                   parameter_bytes=PARAMETER_BYTES))

    def run(self,q,k,v,lengths,scale):
        import torch
        batch=q.shape[0]
        out=torch.empty_like(q)
        lse=torch.empty((batch,16,1),device=q.device,dtype=torch.float32)
        po=torch.empty((batch,13,1,16,1,64),device=q.device,dtype=torch.float32)
        pl=torch.empty((batch,13,1,16,1),device=q.device,dtype=torch.float32)
        params=pack_parameters(self.forward.host,self.combine.host,(q,k,v,out,po,pl,lse,lengths),batch,scale)
        self.launch('forward',params[0],batch,q.device)
        self.launch('combine',params[1],batch,q.device)
        if OBSERVER is not None:
            OBSERVER(q,k,v,lengths,po,pl,out,lse)
        return out,lse


def attention(q,k,v,*,cache_seqlens,causal=True,window_size=(511,0),softmax_scale=None,**kwargs):
    import torch
    if kwargs or causal is not True or window_size != (511,0):
        raise ValueError('attention64 supports only the frozen causal sliding window')
    validate_layout(q,k,v,cache_seqlens,torch)
    scale=48**-.5 if softmax_scale is None else softmax_scale
    if not isinstance(scale,(int,float)) or not math.isfinite(scale):
        raise ValueError('attention64 requires a finite scalar scale')
    with torch.cuda.device(q.device):
        key=torch.cuda.current_device()
        if key not in _BACKENDS:
            _BACKENDS[key]=Backend(q.device)
        return _BACKENDS[key].run(q,k,v,cache_seqlens,scale)[0]
