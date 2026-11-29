"""Cache, capacity and unchanged frozen B1 checks inside the guarded probe."""
def cache_checks(torch, actual, expected, initial, limit):
    from diagnostic_checks import logit_metrics
    rows=[]
    prefix=True
    for i,(a,b,c) in enumerate(zip(actual._layers,expected._layers,initial._layers,strict=True)):
        for field in ('key','value','raw_key','compressed_key','compressed_value'):
            x,y=getattr(a,field),getattr(b,field)
            if x.data_ptr()==y.data_ptr() or x.dtype!=torch.bfloat16 or x.shape!=y.shape:
                raise RuntimeError('cache alias or layout/dtype mismatch')
            metrics=logit_metrics(torch,x.flatten(1),y.flatten(1))
            if not metrics['finite'] or metrics['nrmse']>limit:
                raise RuntimeError(f'active cache numerical mismatch {i}/{field}: {metrics}')
            if field in ('key','value'):
                prefix &= bool(torch.equal(x[:,:initial.length],getattr(c,field)[:,:initial.length]))
                # Unwritten capacity must remain unchanged, not merely close.
                prefix &= bool(torch.equal(x[:,actual.length:],getattr(c,field)[:,actual.length:]))
            rows.append(dict(layer=i,field=field,**metrics))
    if not prefix or actual.length!=expected.length or not torch.equal(actual._next_lengths,expected._next_lengths):
        raise RuntimeError('cache prefix/tail/position corruption')
    return dict(rows=rows,untouched_prefix_and_tail=True,positions_equal=True,nonalias=True)


def boundaries(torch, native, model, runner, base, token, backend, limits):
    from native_graph16 import copy_cache
    from tensorcore_linear import batch_projections
    from diagnostic_checks import logit_metrics
    from timing_v8 import prepare_single_graph
    # Last two legal slots followed by rejection. Existing prefixes and zero
    # capacity are a controlled synthetic boundary state, not a real 16k prefill.
    reference=native.merge([base]*4);candidate=native.merge([base]*4)
    for cache in (reference,candidate):
        cache._length=cache.capacity-2
        cache._next_lengths.fill_(cache.capacity-1)
    metrics=[]
    for _ in range(2):
        ref=native.step(model,token.expand(4).contiguous(),reference)
        with batch_projections(native,torch,backend):
            got=native.step(model,token.expand(4).contiguous(),candidate)
        row=logit_metrics(torch,got,ref);metrics.append(row)
        if not row['finite'] or row['nrmse']>limits['nrmse'] or row['max_abs']>limits['max_abs'] or row['cosine']<limits['min_cosine']:
            raise RuntimeError('last-slot numerical gate failed')
    rejected=[]
    for ids in (token.expand(4).contiguous(),torch.full((4,),-1,device='cuda',dtype=torch.long),torch.full((4,),49152,device='cuda',dtype=torch.long)):
        before=candidate._next_lengths.clone()
        try:
            with batch_projections(native,torch,backend):native.step(model,ids,candidate)
        except ValueError:
            rejected.append(bool(torch.equal(before,candidate._next_lengths)))
        else:
            raise RuntimeError('invalid index/capacity accepted')
    # Refresh with independently owned initial cache, then compare first decode.
    copy_cache(reference,native.merge([base]*4));copy_cache(candidate,native.merge([base]*4))
    ref=native.step(model,token.expand(4).contiguous(),reference)
    with batch_projections(native,torch,backend): got=native.step(model,token.expand(4).contiguous(),candidate)
    refreshed=logit_metrics(torch,got,ref)
    if not refreshed['finite'] or refreshed['nrmse']>limits['nrmse']:
        raise RuntimeError('refresh numerical gate failed')
    a=native.merge([base]);b=native.merge([base])
    prepare_single_graph(model,a)
    with batch_projections(native,torch,backend): prepare_single_graph(model,b)
    for _ in range(32):
        x=runner._advance(token,a,a.length)
        y=runner._advance(token,b,b.length)
        if not torch.equal(x,y):raise RuntimeError('frozen B1 tail changed')
    return dict(capacity_steps=metrics,invalid_rejections=rejected,refresh=refreshed,
        frozen_b1_exact_steps=32,capacity_scope='controlled synthetic final-slot state',
        b1_cache=cache_checks(torch,b,a,base,0.0))
