"""Same-input projection numerics and CUDA Graph operator screening."""
def run_primitives(torch, native, model, backend, output):
    from tensorcore_linear import batch_projections
    from diagnostic_checks import logit_metrics
    import torch.nn.functional as F
    import json
    from launch_diagnosis import ROOT
    limits=json.loads((ROOT/'reports/numerical-contract.json').read_text())['logits']
    rows = []
    layer = model.blocks[0]
    for batch in (1,2,4,8,16,32,64):
        ids = torch.arange(batch,device='cuda',dtype=torch.long)+123
        x = layer.norm1(model._embed_events(ids)).to(torch.bfloat16).contiguous()
        hidden = F.silu(F.linear(x,layer.ffn.w1.weight))*F.linear(x,layer.ffn.w3.weight)
        for name, source, weights in [('out',x,[layer.attn.out_proj.weight]),
                ('w2',hidden,[layer.ffn.w2.weight]),
                ('ffn',x,[layer.ffn.w1.weight,layer.ffn.w3.weight])]:
            destination = torch.empty((batch,weights[0].shape[0]),device='cuda',dtype=torch.bfloat16)
            original = torch.empty_like(destination)
            native.launch(name,(source,*weights,original),batch)
            ptx_tensorcore = None
            with batch_projections(native,torch,backend):
                kernel = native.launch(name,(source,*weights,destination),batch)
                if kernel is not None and hasattr(kernel,'asm'):
                    ptx = kernel.asm['ptx']
                    ptx_tensorcore = 'mma.sync' in ptx and 'bf16' in ptx
                    if batch == 16:
                        (output/f'{name}-batch16.ptx').write_text(ptx)
            metrics = logit_metrics(torch,destination,original)
            if not metrics['finite'] or metrics['nrmse'] > limits['nrmse'] or metrics['cosine'] < limits['min_cosine']:
                raise RuntimeError(f'primitive numerical mismatch: {name}, B{batch}, {metrics}')
            times=[]
            for arm in ('baseline','candidate'):
                from contextlib import nullcontext
                graph = torch.cuda.CUDAGraph()
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with (batch_projections(native,torch,backend) if arm=='candidate' else nullcontext()):
                    with torch.cuda.stream(stream):
                        for _ in range(3): native.launch(name,(source,*weights,destination),batch)
                    torch.cuda.current_stream().wait_stream(stream)
                    torch.cuda.synchronize()
                    with torch.cuda.graph(graph,stream=stream):
                        native.launch(name,(source,*weights,destination),batch)
                torch.cuda.current_stream().wait_stream(stream)
                for repeat in range(3):
                    start,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
                    start.record()
                    for _ in range(128): graph.replay()
                    end.record();end.synchronize()
                    times.append(dict(arm=arm,repeat=repeat,milliseconds=start.elapsed_time(end)/128))
            rows.append(dict(batch=batch,operator=name,metrics=metrics,timings=times,
                tensorcore_ptx=ptx_tensorcore, b1_fallback_exact=bool(torch.equal(original,destination)) if batch==1 else None))
    return rows
