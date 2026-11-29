"""Guarded masked-pool probe draft. No GPU initialization occurs at import."""
import gc
import json
import os
import sys


def gate(metrics, limits):
    if (not metrics['finite'] or metrics['max_abs'] > limits['max_abs']
            or metrics['nrmse'] > limits['nrmse'] or metrics['cosine'] < limits['min_cosine']):
        raise RuntimeError('fixed pool numerical gate failed: ' + str(metrics))


def exact(torch, a, b):
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def snapshot(cache):
    from fixed_pool import tensors
    return [x.clone() for x in tensors(cache)]


def unchanged(torch, cache, saved):
    from fixed_pool import tensors
    return all(exact(torch, x, y) for x, y in zip(tensors(cache), saved, strict=True))


def path(native, template, identity, token, generation=1):
    return dict(id=identity, starts=generation, session=native.merge([template]),
                request=('_advance', (token,)), result=None)


def lifecycle(torch, native, model, templates, tokens, backend, limits, fresh_prefill):
    from fixed_pool import pool_backend, view, tensors
    from masked_pool import MaskedScheduler as PoolScheduler
    from diagnostic_checks import logit_metrics
    from cache_compare_retry import cache_pairs
    first = torch.tensor([tokens[128][0]], device='cuda', dtype=torch.long)
    scheduler = PoolScheduler(model, 8, single_step=lambda p: native.step(model, p['request'][1][0], p['session']))
    paths = [path(native, templates[128 if i % 2 == 0 else 4096], i, first) for i in range(4)]
    references = {(p['id'], p['starts']): native.merge([p['session']]) for p in paths}
    transition_rows = []
    def compare(outputs, label):
        for p, logits in outputs:
            ref = references[(p['id'], p['starts'])]
            expected = native.step(model, p['request'][1][0], ref)
            metric = logit_metrics(torch, logits, expected)
            gate(metric, limits)
            worst = 0.0
            for name, a, b in cache_pairs(p['session'], ref):
                if name in ('gap', 'next_lengths'):
                    if not exact(torch, a, b): raise RuntimeError('lifecycle metadata mismatch')
                elif a.numel():
                    m = logit_metrics(torch, a.flatten(1), b.flatten(1))
                    worst = max(worst, m['nrmse'])
                    if not m['finite'] or m['nrmse'] > limits['nrmse']:
                        raise RuntimeError('lifecycle active cache mismatch')
            transition_rows.append(dict(transition=label, path=p['id'], generation=p['starts'],
                length=p['session'].length, worst_cache_nrmse=worst, **metric))
    generators = [torch.Generator(device='cuda').manual_seed(431 + i) for i in range(4)]
    rng_before = [g.get_state().clone() for g in generators]
    checks = {}
    with pool_backend(backend):
        compare(scheduler.advance(paths, 0), 'initial')
        pointers = {p['id']: [t.data_ptr() for t in tensors(p['session'])] for p in paths}
        saved = snapshot(scheduler.slots.storage)
        # One nonready row, one departed row, two ready rows, four free rows.
        paths[0]['request'] = ('_sample', ())
        paths[1]['request'] = None
        compare(scheduler.advance(list(reversed(paths)), 1), 'holes_and_release')
        checks['inactive_and_free_unchanged'] = all(
            exact(torch, now[[0, 1, 4, 5, 6, 7]], old[[0, 1, 4, 5, 6, 7]])
            for now, old in zip(tensors(scheduler.slots.storage), saved, strict=True))
        checks['survivor_addresses_stable'] = all(pointers[p['id']] == [t.data_ptr() for t in tensors(p['session'])] for p in (paths[0], paths[2], paths[3]))
        old_handle = (1, 1)
        try:
            scheduler.slots.lookup(old_handle)
        except ValueError:
            checks['departed_handle_rejected'] = True
        # Replace a refresh session; reuse a released slot for a new identity.
        survivor_saved = snapshot(paths[0]['session'])
        before_prefill = snapshot(scheduler.slots.storage)
        old_session = paths[2]['session']
        fresh = fresh_prefill(old_session)
        checks['real_prefill_does_not_reuse_bound_session'] = fresh is not old_session and unchanged(torch, scheduler.slots.storage, before_prefill)
        paths[2] = dict(id=2, starts=2, session=fresh, request=('_advance',(first,)), result=None)
        joined = path(native, templates[4096], 4, first)
        paths.append(joined)
        references[(2, 2)] = native.merge([paths[2]['session']])
        references[(4, 1)] = native.merge([joined['session']])
        compare(scheduler.advance(paths, 2), 'refresh_reuse_captured_tile')
        before_stale = snapshot(scheduler.slots.storage)
        try:
            scheduler.slots.bind((1, 2), paths[1]['session'])
        except ValueError:
            checks['stale_retired_session_rejected'] = unchanged(torch, scheduler.slots.storage, before_stale)
        checks['active_logits_and_cache_after_transitions'] = len(transition_rows) == 9
        checks['nonready_survivor_after_refresh_and_join'] = unchanged(torch, paths[0]['session'], survivor_saved)
        checks['generation_refresh'] = (2, 1) not in scheduler.bound and (2, 2) in scheduler.bound
        checks['released_slot_reused'] = scheduler.bound[(2, 2)]['slot'] in (1, 2) and scheduler.bound[(4, 1)]['slot'] in (1, 2)
        checks['independent_rng_no_scheduler_draws'] = all(exact(torch, g.get_state(), before) for g, before in zip(generators, rng_before))
        checks['zero_membership_relocation'] = scheduler.statistics()['membership_relocation_bytes'] == 0
        # An invalid public Graph token must be rejected before any KV mutation.
        graph = next(iter(scheduler.graphs.values()))
        before = snapshot(graph.cache)
        try:
            graph.replay(torch.full_like(graph.tokens, -1), torch.ones_like(graph.active))
        except ValueError:
            checks['invalid_token_no_mutation'] = unchanged(torch, graph.cache, before)
        # Wrong stream is rejected before execution; no extra async work enabled.
        with torch.cuda.stream(torch.cuda.Stream()):
            try:
                scheduler.advance(paths, 3)
            except RuntimeError:
                checks['wrong_stream_rejected'] = True
        # Force the real global-B1 detach branch after prior multi-row ownership.
        for p in paths:
            p['request'] = ('_advance', (first,)) if p['id'] == 0 else None
        singleton = paths[0]
        old_pointer = singleton['session']._layers[0].key.data_ptr()
        compare(scheduler.advance(paths, 4), 'global_singleton_detach')
        checks['global_singleton_detached'] = (
            scheduler.single_steps == 1 and not scheduler.bound
            and singleton['session']._layers[0].key.data_ptr() != old_pointer
            and not getattr(singleton['session'], '_pool_retired', False))
        checks['singleton_logits_cache_reference'] = len(transition_rows) == 10
        stats = scheduler.statistics()
        scheduler.release()
        checks['release_empty'] = not scheduler.bound and not scheduler.graphs
        # Synthetic final-capacity state: preserve unrelated slots and reject
        # the very next step. This is not a claim of an actual 16k prefill.
        edge = PoolScheduler(model, 2)
        p = path(native, templates[128], 19, first)
        p['session']._length = p['session'].capacity - 2
        p['session']._next_lengths.fill_(p['session'].capacity - 1)
        ref = native.merge([p['session']])
        edge_rows = []
        for i in range(2):
            got = edge.advance([p], i)[0][1]
            # At B1 the opt-in TC backend deliberately uses original arithmetic.
            expected = native.step(model, first, ref)
            row = logit_metrics(torch, got, expected)
            gate(row, limits); edge_rows.append(row)
        saved = snapshot(edge.slots.storage)
        try:
            edge.advance([p], 2)
        except ValueError:
            checks['capacity_rejected_without_mutation'] = unchanged(torch, edge.slots.storage, saved)
        edge.release()
    if len(checks) != 17 or not all(checks.values()):
        raise RuntimeError('pool lifecycle check failed: ' + str(checks))
    return dict(checks=checks, statistics=stats, transitions=transition_rows, capacity_steps=edge_rows,
                capacity_scope='controlled synthetic final-capacity state; no real16k prefill claim')


def mask_bits(step):
    """Nonempty changing masks: sparse, alternating, clustered and dense holes."""
    cycle = (0x5555, 0xAAAA, 0x8001, 0x0F0F, 0xF0F0, 0x7FFF, 0xFFFE, 0x8421)
    base = cycle[step % len(cycle)]
    shift = (step // len(cycle)) % 16
    return ((base << shift) | (base >> (16-shift))) & 0xFFFF


def changing_masks(torch, native, model, templates, tokens, backend, limits, output):
    """256 actual masked replays, per-step inactive snapshots and B1 references."""
    from masked_pool import MaskedGraph
    from fixed_pool import pool_backend, tensors, view
    from native_graph16 import NativeGraph
    from ragged_scheduler import merge_ragged
    from diagnostic_checks import logit_metrics
    from cache_compare_retry import cache_pairs
    from payload_direct import write_json
    contexts = [128, 4096] * 8
    first = torch.tensor([tokens[c][0] for c in contexts], device='cuda', dtype=torch.long)
    references = [NativeGraph(model, native.merge([templates[c]]), first[i:i+1])
                  for i,c in enumerate(contexts)]
    cache = merge_ragged([templates[c] for c in contexts])
    saved_capture = snapshot(cache)
    initial_lengths = cache._next_lengths.clone()
    counts = [0]*16
    host_lengths = [templates[c].length for c in contexts]
    rows = []
    with pool_backend(backend):
        graph = MaskedGraph(model, cache, first, torch.ones(16,device='cuda',dtype=torch.int32))
        if not unchanged(torch, cache, saved_capture):
            raise RuntimeError('masked capture changed cache')
        del saved_capture
        for step in range(256):
            bits = mask_bits(step)
            active_rows = [i for i in range(16) if bits & (1 << i)]
            inactive_rows = [i for i in range(16) if not bits & (1 << i)]
            indices = torch.tensor(inactive_rows,device='cuda',dtype=torch.long)
            active = torch.tensor([int(i in active_rows) for i in range(16)],device='cuda',dtype=torch.int32)
            ids = torch.tensor([tokens[c][(step+i) % len(tokens[c])] for i,c in enumerate(contexts)],device='cuda',dtype=torch.long)
            before = [t.index_select(0,indices).clone() for t in tensors(cache)]
            logits = graph.replay(ids,active)
            scratch_finite = bool(torch.isfinite(logits).all())
            if not scratch_finite:
                raise RuntimeError('nonfinite masked scratch outputs')
            inactive_equal = all(exact(torch,t.index_select(0,indices),old)
                for t,old in zip(tensors(cache),before,strict=True))
            if not inactive_equal:
                raise RuntimeError('inactive persistent row changed at masked step '+str(step))
            expected = []
            for i in active_rows:
                reference = references[i]
                reference.tokens.copy_(ids[i:i+1]); reference.graph.replay()
                reference.cache._length += 1
                expected.append(reference.output)
                counts[i] += 1
            metric = logit_metrics(torch,logits[active_rows],torch.cat(expected))
            gate(metric,limits)
            positions = initial_lengths + torch.tensor(counts,device='cuda',dtype=initial_lengths.dtype)
            if not exact(torch,cache._next_lengths,positions):
                raise RuntimeError('changing masks position mismatch')
            rows.append(dict(step=step,active_bits=bits,active_rows=active_rows,
                inactive_rows=inactive_rows,inactive_tensor_count=len(before),
                inactive_bitwise_equal=True,positions_equal=True,scratch_finite=scratch_finite,**metric))
            if (step+1)%32 == 0:
                write_json(output/'masked-progress.json',dict(status='in_progress',steps=step+1,rows=rows))
        cache_rows=[]
        for i, reference in enumerate(references):
            actual=view(cache,i,1,host_lengths[i]+counts[i])
            worst=0.0
            for name,a,b in cache_pairs(actual,reference.cache):
                if name in ('gap','next_lengths'):
                    if not exact(torch,a,b): raise RuntimeError('masked metadata mismatch')
                elif a.numel():
                    metric=logit_metrics(torch,a.flatten(1),b.flatten(1))
                    if not metric['finite'] or metric['nrmse']>limits['nrmse']:
                        raise RuntimeError('masked active cache mismatch: '+name)
                    worst=max(worst,metric['nrmse'])
            if reference.cache.length != host_lengths[i]+counts[i]:
                raise RuntimeError('masked reference length mismatch')
            for layer,base in zip(actual._layers,templates[contexts[i]]._layers,strict=True):
                for name in ('key','value'):
                    a,b=getattr(layer,name),getattr(base,name)
                    if (not exact(torch,a[:,:host_lengths[i]],b[:,:host_lengths[i]])
                            or not exact(torch,a[:,actual.length:],b[:,actual.length:])):
                        raise RuntimeError('masked untouched prefix or tail changed')
            cache_rows.append(dict(path=i,active_steps=counts[i],length=reference.cache.length,
                worst_nrmse=worst,untouched_prefix_tail=True))
        invalid_checks={}
        before=snapshot(cache)
        for name,bad_ids,bad_active in (
                ('negative_token',torch.full_like(first,-1),torch.ones_like(graph.active)),
                ('empty_mask',first,torch.zeros_like(graph.active)),
                ('nonbinary_mask',first,torch.full_like(graph.active,2))):
            try:
                graph.replay(bad_ids,bad_active)
            except ValueError:
                invalid_checks[name]=unchanged(torch,cache,before)
        if len(invalid_checks)!=3 or not all(invalid_checks.values()):
            raise RuntimeError('masked invalid-input no-mutation checks failed')
    return dict(steps=256,batch=16,contexts=contexts,rows=rows,caches=cache_rows,
        checks=invalid_checks,graph=graph.record(),mask_changes=255,
        inactive_scope='full persistent key/value/raw/compressed KV, gap and next_lengths every step',
        reference_scope='one original native B1 graph per path; only active paths advance',
        limitations=['teacher-forcing correctness; no performance conclusion'])


def run(output):
    from launch_diagnosis import ROOT, ACCEPTED, MODEL_ROOT, accepted
    from pathlib import Path
    output = Path(output).resolve()
    accepted.require_guard(output)
    from payload_direct import write_json
    sys.path[:0] = [str(ROOT/'src'), str(ACCEPTED.parent/'src')]
    import torch
    import native16 as native
    from native_graph16 import NativeGraph
    from ragged_scheduler import merge_ragged
    from head_optimization import SharedHead
    from common import load
    from fixed_pool import pool_backend, view, tensors
    from masked_pool import MaskedScheduler as PoolScheduler
    from joint_binning.decode_optimizations import configure
    from joint_binning.decode_v1_sampling_graph import GraphRollingInference
    from joint_binning.rolling_book import EncodedState
    from diagnostic_checks import logit_metrics, independent_sampling
    from cache_compare_retry import cache_pairs
    model, data, identity = load()
    configure(model, json.loads((MODEL_ROOT/'fast_config.json').read_text())['kernels'])
    native._head_rows = SharedHead()
    backend = os.environ['OTTER_POOL_BACKEND']
    limits = json.loads((ROOT/'reports/numerical-contract.json').read_text())['logits']
    sample = data.load(0)
    def runner():
        return GraphRollingInference(model, lob_budget=data.identity['lob_budget'], context_length=16384,
                                     cuda_graph=False, temperature=1.0, top_k=None)
    result = dict(status='in_progress', candidate='masked_fixed_slots', backend=backend, model_identity=identity,
                  teacher_forcing=[], limitations=['bounded teacher forcing; full-task performance is separate'])
    tokens = {c: json.loads((ROOT/f'raw/diagnosis-final-v1/reference-tokens-{c}.json').read_text()) for c in (128, 4096)}
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        templates = {c: runner()._start(EncodedState(sample['prefix'][1:c-1], sample['anchor_gap_ms']), torch.device('cuda'))[1] for c in (128, 4096)}
        for size, contexts in [(1, [128]), (1, [4096]), (16, [128, 4096]*8),
                               (32, [128, 4096]*16), (64, [128, 4096]*32)]:
            first = torch.tensor([tokens[c][0] for c in contexts], device='cuda', dtype=torch.long)
            paths = [path(native, templates[c], i, first[i:i+1]) for i, c in enumerate(contexts)]
            references = [NativeGraph(model, merge_ragged([templates[c] for c in contexts[i:i+16]]), first[i:i+16]) for i in range(0, size, 16)]
            scheduler = PoolScheduler(model, size)
            rows = []
            with pool_backend(backend):
                for step in range(256):
                    ids = torch.tensor([tokens[c][(step+i) % len(tokens[c])] for i, c in enumerate(contexts)], device='cuda', dtype=torch.long)
                    for i, p in enumerate(paths):
                        p['request'] = ('_advance', (ids[i:i+1],))
                    for i, graph in enumerate(references):
                        graph.tokens.copy_(ids[i*16:(i+1)*16]); graph.graph.replay()
                        graph.cache._length += 1
                    outputs = scheduler.advance(list(reversed(paths)) if step % 2 else paths, step)
                    by_id = {p['id']: logits for p, logits in outputs}
                    actual = torch.cat([by_id[i] for i in range(size)])
                    expected = torch.cat([g.output for g in references])
                    metrics = logit_metrics(torch, actual, expected)
                    rows.append(dict(step=step, **metrics))
                    if not metrics['finite'] or metrics['max_abs'] > limits['max_abs'] or metrics['nrmse'] > limits['nrmse'] or metrics['cosine'] < limits['min_cosine']:
                        write_json(output/'pool-failure.json', dict(size=size, contexts=contexts, rows=rows))
                        gate(metrics, limits)
                cache_rows = []
                for i, p in enumerate(paths):
                    initial = templates[contexts[i]]
                    expected_cache = view(references[i//16].cache, i % 16, 1, initial.length+256)
                    actual_cache = p['session']
                    if actual_cache.length != initial.length+256 or not exact(torch, actual_cache._next_lengths, expected_cache._next_lengths):
                        raise RuntimeError('per-path position mismatch')
                    worst = 0.0
                    for name, a, b in cache_pairs(actual_cache, expected_cache):
                        if name in ('next_lengths','gap'):
                            if not exact(torch, a, b): raise RuntimeError('metadata mismatch')
                        elif a.numel():
                            m = logit_metrics(torch, a.flatten(1), b.flatten(1))
                            worst = max(worst, m['nrmse'])
                            if not m['finite'] or m['nrmse'] > limits['nrmse']:
                                raise RuntimeError('active cache numerical mismatch: '+name)
                    for layer, base in zip(actual_cache._layers, initial._layers, strict=True):
                        for name in ('key','value'):
                            a,b = getattr(layer,name),getattr(base,name)
                            if not exact(torch,a[:,:initial.length],b[:,:initial.length]) or not exact(torch,a[:,actual_cache.length:],b[:,actual_cache.length:]):
                                raise RuntimeError('untouched prefix or tail changed')
                    cache_rows.append(dict(path=i, context=contexts[i], length=actual_cache.length,
                                           worst_nrmse=worst, untouched_prefix_tail=True, positions_equal=True))
                result['teacher_forcing'].append(dict(batch=size, contexts=contexts, steps=256, rows=rows,
                    caches=cache_rows, statistics=scheduler.statistics(), graphs=[g.record() for g in scheduler.graphs.values()]))
                if size == 16:
                    mask = torch.ones(49152, dtype=torch.bool, device='cuda'); mask[::17] = False
                    result['sampling'] = independent_sampling(torch, runner, actual[:1].clone(), mask, 95127, steps=32)
            scheduler.release()
            del scheduler, references, paths, actual, expected, outputs, by_id
            gc.collect(); torch.cuda.empty_cache()
            write_json(output/'pool-progress.json', result)
        from pool_timing import start_fresh
        def fresh_prefill(old):
            encoded = EncodedState(sample['prefix'][1:127], sample['anchor_gap_ms'])
            return start_fresh(runner()._start, (encoded, torch.device('cuda'), old))[1]
        result['masked_changing_masks'] = changing_masks(torch, native, model, templates, tokens, backend, limits, output)
        result['lifecycle'] = lifecycle(torch, native, model, templates, tokens, backend, limits, fresh_prefill)
    result['status'] = 'masked_pool_correctness_passed'
    write_json(output/'pool-results.json', result)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, help='Existing guarded output directory')
    run(parser.parse_args().output)
