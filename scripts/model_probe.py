"""Bounded real-model windows. CUDA is imported only inside guarded run()."""
import gc
import json
import sys
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from probe_contract import validate_protocol, validate_window, require_measured


def timed(torch, function, steps, batch, context, **labels):
    torch.cuda.synchronize()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    wall = time.perf_counter()
    start.record()
    for i in range(steps):
        function(i)
    end.record()
    enqueued = time.perf_counter()
    end.synchronize()
    finished = time.perf_counter()
    return validate_window(dict(wall_ms=(finished-wall)*1000,
        gpu_interval_ms=start.elapsed_time(end), enqueue_ms=(enqueued-wall)*1000,
        sync_wait_ms=(finished-enqueued)*1000, steps=steps, batch=batch,
        context=context, **labels))


@contextmanager
def categories(torch, native):
    """Events around eager calls only; never misattribute these to Graph replay."""
    originals = {name: getattr(native, name) for name in
                 ('launch', 'compute_branches', '_update_compression', '_head_rows')}
    records = []
    def measure(label, fn, *args, **kwargs):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        result = fn(*args, **kwargs)
        end.record(); records.append((label, start, end))
        return result
    def launch(name, *args, **kwargs):
        return measure(name, originals['launch'], name, *args, **kwargs)
    class Head:
        def __getitem__(self, grid):
            kernel = originals['_head_rows'][grid]
            return lambda *a, **k: measure('vocabulary', kernel, *a, **k)
    native.launch = launch
    native.compute_branches = lambda *a, **k: measure('attention', originals['compute_branches'], *a, **k)
    native._update_compression = lambda *a, **k: measure('compression', originals['_update_compression'], *a, **k)
    native._head_rows = Head()
    try:
        yield records
    finally:
        for name, value in originals.items():
            setattr(native, name, value)


def sampler_probe(torch, factory, logits, mask, seed, steps):
    from joint_binning import decode_v2_sampling_exact as exact
    from dispatch_instrumentation import dispatch_requests
    original = exact.sample
    branch_calls = []
    names = {}
    def counted(sampler, values, support, generator, enabled):
        branch_calls.append(dict(runner=names[id(sampler)],
            fast=bool(enabled and exact.supports(sampler, values, support, generator)),
            capturing=torch.cuda.is_current_stream_capturing()))
        return original(sampler, values, support, generator, enabled)
    exact.sample = counted
    rows, outputs, states = {}, {}, {}
    try:
        for name in ('original_wrapper', 'plain', 'dispatch_repair'):
            runner = factory()
            names[id(runner)] = name
            generator = torch.Generator(device='cuda').manual_seed(seed)
            if name == 'original_wrapper':
                method = runner._sample
                def wrapped(*args, method=method):
                    begun = time.perf_counter()
                    result = method(*args)
                    unused_host_seconds = time.perf_counter() - begun
                    return result
                runner._sample = wrapped
            support = exact.supports(runner, logits, mask, generator)
            result = []
            def call(_):
                if name == 'dispatch_repair':
                    path = {'runner': runner, 'request': ('_sample', (logits, mask, generator))}
                    dispatch_requests([path], lambda p, token: result.append(token),
                                      queued=True, timings={'sampling': 0.0})
                else:
                    result.append(runner._sample(logits, mask, generator))
            call(0)  # Capture/setup excluded from steady interval, same draw in all arms.
            timing = timed(torch, call, steps, 1, 0, mode=name)
            tokens = torch.cat(result).cpu()
            states[name] = generator.get_state().clone()
            outputs[name] = tokens
            graphs = len(runner._sample_graphs)
            rows[name] = dict(supports=bool(support), graph_entries=graphs,
                captured_kernel_branch=[x for x in branch_calls if x['runner'] == name],
                timing=timing, draws=len(result), tokens=tokens.tolist(),
                valid=bool(((tokens >= 0) & (tokens < mask.numel())).all()))
            if rows[name]['valid']:
                rows[name]['valid'] = bool(mask[tokens.cuda()].all())
            del runner, generator
        comparisons = {}
        for name in ('original_wrapper', 'dispatch_repair'):
            comparisons[name] = dict(tokens_equal=bool(torch.equal(outputs[name], outputs['plain'])),
                                     cuda_rng_equal=bool(torch.equal(states[name], states['plain'])))
        if not all(x['valid'] for x in rows.values()):
            raise RuntimeError('sample selected unsupported token')
        if not all(comparisons['dispatch_repair'].values()):
            raise RuntimeError('dispatch instrumentation changed CUDA RNG or tokens')
        # The old vs restored-fast comparison is reported, never silently assumed.
        return dict(arms=rows, comparisons=comparisons,
                    interpretation='branch counters observe warmup/capture; replay executes captured CUDA graph, not Python branch',
                    independent_generators=True)
    finally:
        exact.sample = original


def calibration(torch, model, activation):
    """Reference FP32/standard BF16 comparison, before any candidate exists."""
    import torch.nn.functional as F
    rows = []
    for name, module in [('q_proj', model.blocks[0].attn.q_proj),
                         ('ffn_w1', model.blocks[0].ffn.w1),
                         ('lm_head', model.lm_head)]:
        x = activation.reshape(-1, 768)[:4]
        with torch.autocast('cuda', enabled=False):
            ref = F.linear(x.float(), module.weight.float(),
                           None if module.bias is None else module.bias.float())
            new = F.linear(x.bfloat16(), module.weight.bfloat16(),
                           None if module.bias is None else module.bias.bfloat16()).float()
        delta = new-ref
        rows.append(dict(operator=name, max_abs=float(delta.abs().max()),
            nrmse=float(delta.square().mean().sqrt()/ref.std(unbiased=False).clamp_min(1e-6)),
            cosine=float(F.cosine_similarity(new.flatten(), ref.flatten(), dim=0))))
    return dict(kind='independent_standard_bf16_vs_fp32', rows=rows,
        activation='real first-block normalized activation; lm_head is a projection-shape calibration, not full-model logit parity',
        limitation='Technical baseline only; candidate must separately pass full model teacher forcing and real end-to-end tests')


def run(output):
    from launch_diagnosis import ROOT, ACCEPTED, PROTOCOL, MODEL_ROOT
    from payload_diagnosis import write_json
    protocol = validate_protocol(json.loads(PROTOCOL.read_text()))
    # Native code and weights remain read-only; numerical execution uses accepted binaries.
    sys.path[:0] = [str(ACCEPTED.parent / 'src'), str(ROOT / 'src')]
    import torch
    import native16 as native
    from common import load
    from native_graph16 import NativeGraph, copy_cache
    from head_optimization import SharedHead
    from timing_v8 import prepare_single_graph
    from joint_binning.decode_optimizations import configure
    from joint_binning.decode_v1_sampling_graph import GraphRollingInference
    from joint_binning.rolling_book import RollingBook, EncodedState, NativeSimulatorLibrary
    from joint_binning.frequency import SharedFrequencyConverter
    from diagnostic_checks import independent_sampling, full_model_calibration, graph_profile
    model, data, identity = load()
    configure(model, json.loads((MODEL_ROOT / 'fast_config.json').read_text())['kernels'])
    native._head_rows = SharedHead()
    class Counts(Counter):
        def append(self, row):
            self[(row['kernel'], row['batch'])] += 1
    native.DISPATCHES = Counts()
    sample = data.load(protocol['case'])
    def factory():
        return GraphRollingInference(model, lob_budget=data.identity['lob_budget'],
            context_length=16384, cuda_graph=False, temperature=1.0, top_k=None)
    library = NativeSimulatorLibrary(MODEL_ROOT / 'lib/otter-native-simulator.so')
    converter = SharedFrequencyConverter.load(data.bins_path)
    book = RollingBook.from_sample(sample['simulator'], library=library, converter=converter, seed=protocol['seed'])
    result = dict(status='in_progress', gpu_execution=True, protocol=protocol,
        model_identity=identity, case=data.manifest['cases'][0], windows=[], eager_attribution=[],
        migration=[], cpu_book=[], calibration=[], sampling=[], graph_profiles=[],
        independent_sampling=[], full_model_calibration=[],
        limitations=['Controlled B16/B8/B4/B1 teacher-token windows are not a complete rolling task.',
                    'Eager attribution is not Graph kernel timing; event insertion overhead is separately measured.',
                    'Host enqueue includes runtime calls; sync_wait is device waiting, not CPU computation.'])
    try:
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            mask = torch.zeros(49152, device='cuda', dtype=torch.bool)
            mask[torch.tensor(book.valid_token_ids, device='cuda', dtype=torch.long)] = True
            for context in protocol['contexts']:
                runner = factory()
                before = time.perf_counter()
                logits, base = runner._start(EncodedState(sample['prefix'][1:context-1], sample['anchor_gap_ms']), torch.device('cuda:0'))
                torch.cuda.synchronize()
                prefill_seconds = time.perf_counter()-before
                result['sampling'].append(dict(context=context, **sampler_probe(torch, factory, logits, mask,
                    protocol['seed'], protocol['steps'])))
                result['independent_sampling'].append(dict(context=context, **independent_sampling(
                    torch, factory, logits, mask, protocol['seed'])))
                # Generate reference feedback tokens on the real frozen B1 path.
                trace = native.merge([base])
                prepare_single_graph(model, trace)
                gen = torch.Generator(device='cuda').manual_seed(protocol['seed']+context)
                tokens = []
                values = logits
                for _ in range(protocol['steps']):
                    token = runner._sample(values, mask, gen)
                    tokens.append(token.clone())
                    values = runner._advance(token, trace, trace.length)
                torch.cuda.synchronize()
                token_ids = torch.cat(tokens).cpu().tolist()
                write_json(output / f'reference-tokens-{context}.json', token_ids)
                del trace, values
                result['full_model_calibration'].append(dict(context=context,
                    **full_model_calibration(torch, model, native, runner, base, tokens)))
                write_json(output / 'probe-progress.json', result)
                # Actual simulator CPU calls, outside GPU timing. Short controlled trace only.
                cpu_start = time.perf_counter(); events = errors = 0
                cpu_book = RollingBook.from_sample(sample['simulator'], library=library,
                    converter=converter, seed=protocol['seed'])
                try:
                    for token in token_ids:
                        event = cpu_book.decode(token)
                        if event is None:
                            errors += 1
                        else:
                            cpu_book.apply(event); events += 1
                finally:
                    cpu_book.close()
                result['cpu_book'].append(dict(context=context, events=events, undecodable=errors,
                    wall_ms=(time.perf_counter()-cpu_start)*1000,
                    scope='book construction, decode/apply, close on diagnostic token trace; no GPU wait'))
                for batch in protocol['batches']:
                    packed = native.merge([base]*batch)
                    batch_tokens = [t.expand(batch).contiguous() for t in tokens]
                    if batch == 1:
                        target = native.merge([base])
                        prepare_single_graph(model, target)
                        def graph_step(i):
                            return runner._advance(batch_tokens[i], target, target.length)
                        backend = 'frozen_A_Graph_B1'
                        engine = None
                    else:
                        engine = NativeGraph(model, packed, batch_tokens[0])
                        target = engine.cache
                        def graph_step(i):
                            engine.tokens.copy_(batch_tokens[i]); engine.graph.replay()
                            engine.cache._length += 1
                            return engine.output.clone()  # Match scheduler-owned output lifetime.
                        backend = 'native_batch_graph_shared_head'
                    for i in range(protocol['warmup']):
                        graph_step(i)
                    for repeat in range(protocol['repeats']):
                        copy_cache(target, packed)
                        row = timed(torch, graph_step, protocol['steps'], batch, context,
                                    repeat=repeat, backend=backend, prefill_seconds=prefill_seconds)
                        result['windows'].append(row)
                    result['graph_profiles'].append(graph_profile(torch, model, native, runner,
                        packed, batch_tokens, target, graph_step, context, batch, timed))
                    eager = native.merge([base]*batch)
                    # Reset between matched eager arms; instrumented timings are not speed claims.
                    steps = min(8, protocol['steps'])
                    for instrumented in (False, True):
                        copy_cache(eager, packed)
                        def eager_step(i):
                            native.step(model, batch_tokens[i], eager, validate=False)
                        if instrumented:
                            with categories(torch, native) as measured:
                                row = timed(torch, eager_step, steps, batch, context, instrumented=True)
                            totals = Counter()
                            for name, start, end in measured:
                                totals[name] += start.elapsed_time(end)
                            row['category_event_ms'] = dict(totals)
                            row['unattributed_includes'] = ['embedding', 'norm', 'residual', 'host gaps']
                        else:
                            eager_step(0); copy_cache(eager, packed)
                            row = timed(torch, eager_step, steps, batch, context, instrumented=False)
                        result['eager_attribution'].append(row)
                    moved = timed(torch, lambda _: copy_cache(eager, packed), 3, batch, context,
                                  scope='full capacity cache copy, not scheduler migration frequency')
                    moved['bytes_per_copy'] = sum(getattr(l, n).numel()*getattr(l,n).element_size()
                        for l in packed._layers for n in ('key','value','raw_key','compressed_key','compressed_value'))
                    result['migration'].append(moved)
                    if batch == 1:
                        activation = []
                        handle = model.blocks[0].norm1.register_forward_hook(lambda m,a,y: activation.append(y.detach().clone()))
                        try:
                            native.step(model, batch_tokens[0], eager, validate=False)
                        finally:
                            handle.remove()
                        result['calibration'].append(dict(context=context, **calibration(torch,model,activation[0])))
                    del engine, target, packed, eager, batch_tokens
                    gc.collect(); torch.cuda.empty_cache()
                    write_json(output / 'probe-progress.json', result)
                del base, logits, runner
                gc.collect(); torch.cuda.empty_cache()
            result['status'] = 'measured'
            result['allocator_peak_bytes'] = torch.cuda.max_memory_allocated()
            result['versions'] = dict(torch=torch.__version__, cuda=torch.version.cuda)
            require_measured(result)
            write_json(output / 'probe-results.json', result)
    finally:
        book.close()
