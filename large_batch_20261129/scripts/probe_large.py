"""Real-weight primitives and same-token/mask model comparisons, guardian only."""
import gc
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

STAGE=Path(__file__).resolve().parents[1]
ROOT=STAGE.parent


def write(path,data):
    from payload_large import write_json
    write_json(path,data)


def metric(torch,a,b):
    from diagnostic_checks import logit_metrics
    row=logit_metrics(torch,a.reshape(a.shape[0],-1),b.reshape(b.shape[0],-1))
    row['byte_equal']=torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))
    return row


def passes(row,limits):
    return row['finite'] and row['max_abs']<=limits['max_abs'] and row['nrmse']<=limits['nrmse'] and row['cosine']>=limits['min_cosine']


def graph_capture(torch,fn):
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn();fn()
    torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream): output=fn()
    torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize()
    graph.replay();torch.cuda.synchronize()
    return graph,output,stream


def paired_time(torch,graphs,repeats=5,steps=64,prepare=None):
    """Alternating paired order; CUDA interval includes any enqueue gaps."""
    rows=[]
    for repeat in range(repeats):
        order=list(range(len(graphs)))
        if repeat%2:order.reverse()
        for arm in order:
            if prepare is not None:prepare(arm)
            torch.cuda.synchronize()
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            begun=time.perf_counter();start.record()
            for _ in range(steps):graphs[arm].replay()
            end.record();end.synchronize()
            rows.append(dict(repeat=repeat,arm=arm,steps=steps,
                gpu_interval_ms_per_step=start.elapsed_time(end)/steps,
                wall_ms_per_step=(time.perf_counter()-begun)*1000/steps))
    medians=[statistics.median(r['gpu_interval_ms_per_step'] for r in rows if r['arm']==a) for a in range(len(graphs))]
    return dict(rows=rows,median_gpu_interval_ms=medians,scope='fixed input Graph replays; elapsed GPU interval includes any host enqueue gaps')


def load():
    import torch
    from common import load as load_model
    from launch_diagnosis import MODEL_ROOT
    from joint_binning.decode_optimizations import configure
    from joint_binning.decode_v1_sampling_graph import GraphRollingInference
    from joint_binning.rolling_book import EncodedState
    model,data,identity=load_model()
    configure(model,json.loads((MODEL_ROOT/'fast_config.json').read_text())['kernels'])
    sample=data.load(0)
    def template(context):
        runner=GraphRollingInference(model,lob_budget=data.identity['lob_budget'],context_length=16384,
            cuda_graph=False,temperature=1.0,top_k=None)
        return runner._start(EncodedState(sample['prefix'][1:context-1],sample['anchor_gap_ms']),torch.device('cuda'))[1]
    return torch,model,data,identity,template


def primitives(output):
    from fixed_pool import pool_backend
    from large_head import LargeHead,VARIANTS as HEADS
    from large_projections import launch as project,VARIANTS as PROJECTS
    import large_attention
    import native16
    import fixed_rows16
    from head_optimization import SharedHead
    torch,model,data,identity,template=load()
    limits=json.loads((ROOT/'reports/numerical-contract.json').read_text())['logits']
    records=[];dispatches=[]
    large_attention.DISPATCHES=dispatches
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        gen=torch.Generator(device='cuda').manual_seed(71029)
        for batch in (16,32,64):
            source=torch.randn(batch,768,device='cuda',dtype=torch.bfloat16,generator=gen)
            def reference_head():
                for i in range(0,batch,16):
                    SharedHead()[(192,min(16,batch-i))](source[i:i+16],model.lm_head.weight,expected[i:i+16],N=256,num_warps=4,num_stages=3)
                return expected
            expected=torch.empty(batch,49152,device='cuda',dtype=torch.bfloat16)
            base=graph_capture(torch,reference_head)
            for variant in HEADS:
                actual=torch.empty_like(expected);adapter=LargeHead(variant,observer=dispatches.append)
                def candidate_head():
                    kernel=adapter[(192,batch)](source,model.lm_head.weight,actual,N=256,num_warps=4,num_stages=3)
                    if hasattr(kernel,'asm') and not (output/f'head-{variant}.ptx').exists():
                        (output/f'head-{variant}.ptx').write_text(kernel.asm['ptx'])
                    return actual
                cand=graph_capture(torch,candidate_head)
                row=dict(operation='head',batch=batch,variant=variant,**metric(torch,actual,expected))
                row['accepted']=passes(row,limits)
                if row['accepted']:row['timing']=paired_time(torch,[base[0],cand[0]],steps=128)
                records.append(row);write(output/'primitive-progress.json',dict(status='in_progress',records=records));del cand,adapter,actual
            del base,source,expected
            block=model.blocks[0]
            for name in ('out','w2','ffn'):
                width=2048 if name=='w2' else 768
                source=torch.randn(batch,1,width,device='cuda',dtype=torch.bfloat16,generator=gen)
                weight=block.attn.out_proj.weight if name=='out' else block.ffn.w2.weight if name=='w2' else block.ffn.w1.weight
                expected=torch.empty(batch,1,weight.shape[0],device='cuda',dtype=torch.bfloat16)
                def values(dest):return (source,weight,block.ffn.w3.weight,dest) if name=='ffn' else (source,weight,dest)
                def reference_projection():native16.launch(name,values(expected),batch);return expected
                base=graph_capture(torch,reference_projection)
                for variant in PROJECTS:
                    actual=torch.empty_like(expected)
                    def candidate_projection():
                        kernel=project(name,values(actual),batch,variant=variant)
                        if hasattr(kernel,'asm') and not (output/f'{name}-{variant}.ptx').exists():
                            (output/f'{name}-{variant}.ptx').write_text(kernel.asm['ptx'])
                        return actual
                    cand=graph_capture(torch,candidate_projection)
                    row=dict(operation=name,batch=batch,variant=variant,**metric(torch,actual,expected))
                    row['accepted']=passes(row,limits)
                    if row['accepted']:row['timing']=paired_time(torch,[base[0],cand[0]],steps=128)
                    records.append(row);write(output/'primitive-progress.json',dict(status='in_progress',records=records));del actual,cand
                del base,source,expected
            for lengths_name,lengths in [('long',[4096]*batch),('mixed',[1,128,4096,16384]*(batch//4))]:
                q=torch.randn(batch,1,16,48,device='cuda',dtype=torch.bfloat16,generator=gen)
                # Nondegenerate controlled inputs isolate the attention operator;
                # real model/cache semantics are checked by the replay probe.
                k=torch.randn(batch,16384,1,48,device='cuda',dtype=torch.bfloat16,generator=gen)*0.1
                v=torch.randn(batch,16384,1,48,device='cuda',dtype=torch.bfloat16,generator=gen)*0.1
                pos=torch.tensor(lengths,device='cuda',dtype=torch.int32)
                def reference_attention():
                    return torch.cat([fixed_rows16.attention(q[i:i+16],k[i:i+16],v[i:i+16],cache_seqlens=pos[i:i+16]) for i in range(0,batch,16)])
                def candidate_attention():return large_attention.attention(q,k,v,cache_seqlens=pos)
                base=graph_capture(torch,reference_attention);cand=graph_capture(torch,candidate_attention)
                row=dict(operation='attention',batch=batch,variant='native64',lengths=lengths_name,**metric(torch,cand[1],base[1]))
                row['reference_nonzero']=bool((base[1].flatten(1).abs().sum(1)>0).all())
                row['accepted']=passes(row,limits) and row['byte_equal'] and row['reference_nonzero']
                if row['accepted']:row['timing']=paired_time(torch,[base[0],cand[0]],steps=128)
                records.append(row);del base,cand,q,k,v,pos
            write(output/'primitive-progress.json',dict(status='in_progress',records=records))
        write(output/'primitive-results.json',dict(status='screen_complete',model=identity,records=records,dispatches=dispatches,
            limitations=['Actual model weights; randomized nonzero operator inputs. Model teacher forcing remains mandatory.',
                         'Attention K/V are controlled random tensors, not a real16k prefill.']))


def run(output,mode,profile):
    from launch_diagnosis import accepted
    accepted.require_guard(output)
    if mode=='primitives':return primitives(output)
    if mode=='replay':return replay(output,profile)
    if mode=='correctness':return correctness(output,profile)
    if mode=='full':return full(output,profile)
    raise ValueError('unknown mode')


def replay(output,profile):
    import native16
    import large_attention
    from fixed_pool import pool_backend,tensors,view
    from masked_pool import MaskedGraph
    from large_backend import backend
    from native_graph16 import copy_cache
    from ragged_scheduler import merge_ragged
    from cache_compare_retry import cache_pairs
    from profiles import PROFILES
    torch,model,data,identity,make_template=load()
    limits=json.loads((ROOT/'reports/numerical-contract.json').read_text())['logits']
    names=['head-best','attention','wide','wide-out','wide-w2','wide-ffn','wide-projections','wide-tc'] if profile=='sweep' else [profile]
    result=dict(status='in_progress',model=identity,profiles=names,records=[],limits=limits,
        reference='delivered native masked pool; identical tokens, masks, positions and cache initialization',
        scope='teacher forcing and fixed-work decode; excludes sampling, host simulation, admission and prefill')
    tokens={c:json.loads((ROOT/f'raw/diagnosis-final-v1/reference-tokens-{c}.json').read_text()) for c in (128,4096)}
    dispatches=[];large_attention.DISPATCHES=dispatches
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        templates={c:make_template(c) for c in (128,4096)}
        for batch,contexts,sparse in [(32,[4096]*32,False),(64,[128,4096]*32,False),(64,[128,4096]*32,True)]:
            initial=merge_ragged([templates[c] for c in contexts])
            initial_lengths=[templates[c].length for c in contexts]
            ids=torch.tensor([[tokens[c][(s+i)%len(tokens[c])] for i,c in enumerate(contexts)] for s in range(256)],device='cuda',dtype=torch.long)
            if sparse:
                from masked_pool_probe import mask_bits
                mask_rows=[[int(mask_bits(s)&(1<<(i%16))!=0) for i in range(batch)] for s in range(256)]
            else:mask_rows=[[1]*batch for _ in range(256)]
            masks=torch.tensor(mask_rows,device='cuda',dtype=torch.int32)
            with pool_backend('native'):
                reference=MaskedGraph(model,native16.select(initial,list(range(batch))),ids[0],masks[0])
            for name in names:
                copy_cache(reference.cache,initial)
                with backend(name,dispatch_hook=dispatches.append):
                    candidate=MaskedGraph(model,native16.select(initial,list(range(batch))),ids[0],masks[0])
                rows=[];counts=[0]*batch;accepted=True
                for step in range(256):
                    active=[i for i,a in enumerate(mask_rows[step]) if a]
                    inactive=[i for i,a in enumerate(mask_rows[step]) if not a]
                    index=torch.tensor(inactive,device='cuda',dtype=torch.long)
                    before=[t.index_select(0,index).clone() for t in tensors(candidate.cache)] if inactive else []
                    if step%2:
                        actual=candidate.replay(ids[step],masks[step],validate=False)
                        expected=reference.replay(ids[step],masks[step],validate=False)
                    else:
                        expected=reference.replay(ids[step],masks[step],validate=False)
                        actual=candidate.replay(ids[step],masks[step],validate=False)
                    row=dict(step=step,active_rows=len(active),**metric(torch,actual[active],expected[active]))
                    row['inactive_unchanged']=all(torch.equal(t.index_select(0,index).contiguous().view(torch.uint8),saved.contiguous().view(torch.uint8)) for t,saved in zip(tensors(candidate.cache),before)) if inactive else True
                    row['scratch_finite']=bool(torch.isfinite(actual).all())
                    row['positions_equal']=torch.equal(candidate.cache._next_lengths,reference.cache._next_lengths)
                    rows.append(row)
                    for i in active:counts[i]+=1
                    if not passes(row,limits) or not all(row[k] for k in ('inactive_unchanged','scratch_finite','positions_equal')):
                        accepted=False
                        torch.save(dict(actual=actual.cpu(),expected=expected.cpu(),tokens=ids[step].cpu(),mask=masks[step].cpu()),output/f'failure-{name}-b{batch}-sparse{sparse}.pt')
                        break
                cache_rows=[]
                if accepted:
                    for i in range(batch):
                        actual=view(candidate.cache,i,1,initial_lengths[i]+counts[i])
                        expected=view(reference.cache,i,1,initial_lengths[i]+counts[i])
                        worst=0.0
                        for field,a,b in cache_pairs(actual,expected):
                            if field in ('gap','next_lengths'):
                                if not torch.equal(a,b):accepted=False
                            elif a.numel():
                                m=metric(torch,a.flatten(1),b.flatten(1));worst=max(worst,m['nrmse'])
                                if not m['finite'] or m['nrmse']>limits['nrmse']:accepted=False
                        cache_rows.append(dict(row=i,active_steps=counts[i],worst_nrmse=worst))
                record=dict(profile=name,batch=batch,contexts=contexts,sparse=sparse,accepted=accepted,
                    steps=len(rows),rows=rows,caches=cache_rows,graphs=[reference.record(),candidate.record()])
                if accepted:
                    class Sequence:
                        def __init__(self,graph):self.graph,self.index=graph,0
                        def replay(self):
                            self.graph.replay(ids[self.index],masks[self.index],validate=False);self.index+=1
                    sequences=[Sequence(reference),Sequence(candidate)]
                    def reset(arm):
                        copy_cache(sequences[arm].graph.cache,initial);sequences[arm].index=0
                    record['timing']=paired_time(torch,sequences,repeats=3,steps=128,prepare=reset)
                    a,b=record['timing']['median_gpu_interval_ms'];record['latency_ratio']=b/a
                    record['logical_steps_per_trial']=sum(sum(row) for row in mask_rows[:128])
                result['records'].append(record)
                write(output/'replay-progress.json',result)
                del candidate,rows,cache_rows,record
                gc.collect();torch.cuda.empty_cache()
            del reference,initial,ids,masks
            gc.collect();torch.cuda.empty_cache()
        result['status']='fixed_work_screen_complete';result['dispatches']=dispatches
        result['profile_acceptance']={name:all(r['accepted'] for r in result['records'] if r['profile']==name) for name in names}
        write(output/'replay-results.json',result)


def correctness(output,profile):
    import fixed_pool
    import large_attention
    import masked_pool_probe
    from large_backend import backend
    original=fixed_pool.pool_backend
    old_dispatches=large_attention.DISPATCHES
    dispatches=[]
    try:
        large_attention.DISPATCHES=dispatches
        fixed_pool.pool_backend=lambda ignored='native':backend(profile,dispatch_hook=dispatches.append)
        masked_pool_probe.run(output)
        result=json.loads((output/'pool-results.json').read_text())
        result['large_batch_profile']=profile
        result['scope_extension']='Requires separate B64 changing-mask replay proof; inherited sparse test is B16.'
        write(output/'pool-results.json',result)
    finally:
        fixed_pool.pool_backend=original
        large_attention.DISPATCHES=old_dispatches
        write(output/'large-dispatches.json',dict(profile=profile,
            scope='eager and CUDA graph capture submissions; not replay counts',
            records=[dict(row,profile=profile) for row in dispatches]))


def full(output,profile):
    import fixed_pool
    import large_attention
    from masked_pool import MaskedScheduler,load_qkv
    from large_backend import backend
    from pool_full_task import run as run_full
    from profiles import PROFILES
    old_scheduler,old_backend=fixed_pool.PoolScheduler,fixed_pool.pool_backend
    old_dispatches=large_attention.DISPATCHES
    dispatches=[]
    try:
        large_attention.DISPATCHES=dispatches
        fixed_pool.PoolScheduler=MaskedScheduler
        fixed_pool.pool_backend=lambda ignored='native':backend(profile,dispatch_hook=dispatches.append)
        run_full(output)
        result=json.loads((output/'full-results.json').read_text())
        result['scheduler_variant']='masked_fixed_slots'
        result['large_batch_profile']=profile
        result['large_batch_configuration']=PROFILES[profile]
        result['masked_qkv_build']=load_qkv()[2]
        write(output/'full-results.json',result)
    finally:
        fixed_pool.PoolScheduler,fixed_pool.pool_backend=old_scheduler,old_backend
        large_attention.DISPATCHES=old_dispatches
        write(output/'large-dispatches.json',dict(profile=profile,
            scope='eager and CUDA graph capture submissions; not replay counts',
            records=[dict(row,profile=profile) for row in dispatches]))
