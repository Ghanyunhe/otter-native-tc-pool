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
    names=['head32','attention','wide','wide-out','wide-w2','wide-ffn','wide-projections','wide-tc'] if profile=='sweep' else [profile]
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
    import masked_pool_probe
    from large_backend import backend
    original=fixed_pool.pool_backend
    try:
        fixed_pool.pool_backend=lambda ignored='native':backend(profile)
        masked_pool_probe.run(output)
        result=json.loads((output/'pool-results.json').read_text())
        result['large_batch_profile']=profile
        result['scope_extension']='Requires separate B64 changing-mask replay proof; inherited sparse test is B16.'
        write(output/'pool-results.json',result)
    finally:
        fixed_pool.pool_backend=original


def full(output,profile):
    import fixed_pool
    from masked_pool import MaskedScheduler,load_qkv
    from large_backend import backend
    from pool_full_task import run as run_full
    from profiles import PROFILES
    old_scheduler,old_backend=fixed_pool.PoolScheduler,fixed_pool.pool_backend
    try:
        fixed_pool.PoolScheduler=MaskedScheduler
        fixed_pool.pool_backend=lambda ignored='native':backend(profile)
        run_full(output)
        result=json.loads((output/'full-results.json').read_text())
        result['scheduler_variant']='masked_fixed_slots'
        result['large_batch_profile']=profile
        result['large_batch_configuration']=PROFILES[profile]
        result['masked_qkv_build']=load_qkv()[2]
        write(output/'full-results.json',result)
    finally:
        fixed_pool.PoolScheduler,fixed_pool.pool_backend=old_scheduler,old_backend
