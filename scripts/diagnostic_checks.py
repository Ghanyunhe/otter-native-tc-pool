"""Guarded GPU diagnostics; no CUDA work at import time."""
import ctypes
from collections import Counter
from contextlib import contextmanager
from pathlib import Path


class GraphEvents:
    """Explicit external event nodes, supported since CUDA 11.1.

    Ordinary capture-time events encode dependencies without recording replay
    timestamps. cudaEventRecordExternal is required here (cuda_runtime_api.h).
    Keep all events alive until the instrumented graphs have been destroyed.
    """
    def __init__(self, torch, capacity=512):
        self.torch = torch
        libraries = {line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()
                     if '/libcudart.so.' in line}
        if len(libraries) != 1:
            raise RuntimeError('cannot identify the loaded CUDA runtime')
        self.library = ctypes.CDLL(libraries.pop())
        self.record = self.library.cudaEventRecordWithFlags
        self.record.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint]
        self.record.restype = ctypes.c_int
        self.events = [torch.cuda.Event(enable_timing=True) for _ in range(capacity)]
        for event in self.events:
            event.record()  # Materialize handles BEFORE capture.
        torch.cuda.synchronize()
        self.offset = 0
        self.banks = {}
        self.bank = None

    def stamp(self):
        if self.offset >= len(self.events):
            raise RuntimeError('graph event capacity exhausted')
        event = self.events[self.offset]
        self.offset += 1
        code = self.record(event.cuda_event, self.torch.cuda.current_stream().cuda_stream, 1)
        if code:
            raise RuntimeError(f'cudaEventRecordWithFlags failed: {code}')
        return event

    def measure(self, label, function, *args, **kwargs):
        if not self.torch.cuda.is_current_stream_capturing() or self.bank is None:
            return function(*args, **kwargs)
        start = self.stamp()
        result = function(*args, **kwargs)
        end = self.stamp()
        self.banks[self.bank].append((label, start, end))
        return result

    @contextmanager
    def instrument(self, native, frozen=False):
        """Patch only Python dispatch during capture; restore it before replay."""
        patches = []
        def patch(obj, name, label):
            original = getattr(obj, name)
            patches.append((obj, name, original))
            setattr(obj, name, lambda *a, **kw: self.measure(label, original, *a, **kw))
        if frozen:
            from joint_binning import xun_decode as xd
            root, name = xd, 'xun_step'
            for obj, method, label in [
                (xd, 'compute_branches', 'attention'),
                (xd, '_update_compression', 'compression'),
                (xd, 'block_norm', 'norm'),
                (xd, 'residual_norm', 'norm'),
                (xd, 'feed_forward', 'ffn'),
                (xd.decode_qkv_fused, 'prepare', 'qkv'),
                (xd.decode_norm_qkv_gate_vector_shuffle_prefetch, 'fused', 'norm_qkv'),
                (xd.decode_mix_out, 'try_project', 'mix_out'),
                (xd.decode_post_rows24_shuffle_prefetch, 'post', 'residual_norm_ffn'),
                (xd.decode_lm_head_tile, 'try_head', 'vocabulary'),
            ]:
                patch(obj, method, label)
        else:
            root, name = native, 'step'
            original_launch = native.launch
            patches.append((native, 'launch', original_launch))
            native.launch = lambda label, *a, **kw: self.measure(label, original_launch, label, *a, **kw)
            patch(native, 'compute_branches', 'attention')
            patch(native, '_update_compression', 'compression')
            original_head = native._head_rows
            owner = self
            class Head:
                def __getitem__(self, grid):
                    function = original_head[grid]
                    return lambda *a, **kw: owner.measure('vocabulary', function, *a, **kw)
            patches.append((native, '_head_rows', original_head))
            native._head_rows = Head()
        original = getattr(root, name)
        patches.append((root, name, original))
        def step(*a, **kw):
            if not self.torch.cuda.is_current_stream_capturing():
                return original(*a, **kw)
            self.bank = 'skip' if kw.get('skip_compression', False) else 'full'
            if self.bank in self.banks:
                raise RuntimeError('unexpected duplicate graph capture')
            self.banks[self.bank] = []
            try:
                return self.measure('total', original, *a, **kw)
            finally:
                self.bank = None
        setattr(root, name, step)
        try:
            yield self
        finally:
            for obj, name, original in reversed(patches):
                setattr(obj, name, original)

    def read(self, bank):
        totals = Counter()
        for label, start, end in self.banks[bank]:
            totals[label] += start.elapsed_time(end)
        if not totals or totals['total'] <= 0:
            raise RuntimeError('no graph replay timestamps')
        categories = sum(v for k, v in totals.items() if k != 'total')
        if categories > totals['total'] + .01:
            raise RuntimeError('overlapping categories cannot be ranked')
        totals['other_and_event_overhead'] = totals['total'] - categories
        return dict(totals)


def independent_sampling(torch, factory, logits, mask, seed, steps=32):
    from dispatch_instrumentation import dispatch_requests
    def trial(order, extra=False):
        streams = [torch.cuda.Stream() for _ in range(3)]
        runners = [factory() for _ in streams]
        generators = [torch.Generator(device='cuda').manual_seed(seed + i) for i in range(3)]
        sequences = [[] for _ in streams]
        for stream in streams:
            stream.wait_stream(torch.cuda.current_stream())
        for k in range(steps):
            for i in order:
                with torch.cuda.stream(streams[i]):
                    # An extra draw on path 2 must not perturb paths 0 or 1.
                    if extra and i == 2:
                        runners[i]._sample(logits, mask, generators[i])
                    path = {'runner': runners[i], 'request': ('_sample', (logits, mask, generators[i]))}
                    dispatch_requests([path], lambda p, t: sequences[i].append(t),
                                      queued=True, timings={'sampling': 0.0})
        torch.cuda.synchronize()
        return ([torch.cat(seq).cpu() for seq in sequences],
                [gen.get_state().clone() for gen in generators],
                [len(r._sample_graphs) for r in runners])
    expected, states, counts = trial([0, 1, 2])
    reordered, reordered_states, reordered_counts = trial([2, 0, 1])
    disturbed, disturbed_states, _ = trial([1, 2, 0], extra=True)
    checks = dict(
        reordered_tokens=all(torch.equal(a,b) for a,b in zip(expected, reordered)),
        reordered_rng=all(torch.equal(a,b) for a,b in zip(states, reordered_states)),
        unaffected_tokens=all(torch.equal(expected[i], disturbed[i]) for i in (0,1)),
        unaffected_rng=all(torch.equal(states[i], disturbed_states[i]) for i in (0,1)),
        disturbed_rng_changes=not torch.equal(states[2], disturbed_states[2]),
        graph_per_stream=counts == reordered_counts == [1,1,1],
        masks=all(bool(mask[seq.cuda()].all()) for seq in expected + reordered + disturbed))
    if not all(checks.values()):
        raise RuntimeError(f'independent sampling failed: {checks}')
    return dict(checks=checks, paths=3, steps=steps, seeds=[seed+i for i in range(3)],
                tokens=[t.tolist() for t in expected], actual_cuda_streams=True)


def graph_profile(torch, model, native, runner, packed, tokens, baseline, baseline_step,
                  context, batch, timed):
    from native_graph16 import NativeGraph, copy_cache
    from timing_v8 import prepare_single_graph
    events = GraphEvents(torch)
    with events.instrument(native, frozen=batch == 1):
        if batch == 1:
            target = native.merge([packed])
            prepare_single_graph(model, target)
            engine = None
            def replay(i):
                return runner._advance(tokens[i], target, target.length)
        else:
            engine = NativeGraph(model, packed, tokens[0])
            target = engine.cache
            def replay(i):
                engine.tokens.copy_(tokens[i]); engine.graph.replay()
                target._length += 1
                return engine.output.clone()
    pairs = []
    for repeat in range(3):
        order = ('plain', 'instrumented') if repeat % 2 == 0 else ('instrumented', 'plain')
        for arm in order:
            cache, step = (baseline, baseline_step) if arm == 'plain' else (target, replay)
            copy_cache(cache, packed)
            pairs.append(timed(torch, step, len(tokens), batch, context, repeat=repeat, arm=arm))
    # Paired tokens/caches; timings are observed from the latest completed replay.
    copy_cache(target, packed); copy_cache(baseline, packed)
    segments = []
    for i in range(16):
        length = target.length
        bank = 'full'
        if batch == 1:
            start = length + 1 - model.cfg.xun_kernel_size
            if start < 0 or start % model.cfg.xun_kernel_stride != 0:
                bank = 'skip'
        expected = baseline_step(i)
        observed = replay(i)
        torch.cuda.synchronize()
        if not torch.equal(expected, observed):
            raise RuntimeError('Graph event instrumentation changed logits')
        segments.append(dict(step=i, bank=bank, milliseconds=events.read(bank)))
    for a,b in zip(baseline._layers, target._layers, strict=True):
        for name in ('key', 'value', 'raw_key', 'compressed_key', 'compressed_value'):
            if not torch.equal(getattr(a,name), getattr(b,name)):
                raise RuntimeError('Graph instrumentation changed cache')
    result = dict(context=context, batch=batch, method='cudaEventRecordExternal graph nodes',
        event_count=events.offset, pairs=pairs, segments=segments,
        logits_exact=True, cache_exact=True,
        scope='Actual replay intervals; category event overhead remains included, calibrated by paired plain windows')
    # Graphs must release references to externally owned event nodes first.
    if batch == 1:
        target._graph = None
    del replay, engine, target
    return result


def logit_metrics(torch, actual, reference):
    """Worst per-row error, including broadcast B1 reference comparisons."""
    import torch.nn.functional as F
    actual, reference = torch.broadcast_tensors(actual.float(), reference.float())
    delta = actual-reference
    return dict(finite=bool(torch.isfinite(actual).all() & torch.isfinite(reference).all()),
        max_abs=float(delta.abs().max()),
        nrmse=float((delta.square().mean(-1).sqrt()/reference.std(-1, unbiased=False).clamp_min(1e-6)).max()),
        cosine=float(F.cosine_similarity(actual, reference, dim=-1).min()))


def full_model_calibration(torch, model, native, runner, base, tokens, steps=256):
    """Compare independent standard BF16 projections with frozen fast BF16.

    Both use the same teacher tokens and initial cache. This calibrates normal
    BF16 implementation differences, not an FP32 end-to-end accuracy claim.
    """
    from joint_binning.decode_optimizations import configure
    from timing_v8 import prepare_single_graph
    flags = model._decode_optimizations
    fast = native.merge([base])
    prepare_single_graph(model, fast)
    # A real B16 F.linear reference exercises standard BF16 matrix products,
    # unlike B1 GEMV whose accumulation can match the frozen path bitwise.
    standard = native.merge([base] * 16)
    standard._optimizations = frozenset()
    rows = []
    try:
        for i in range(steps):
            token = tokens[i % len(tokens)]
            actual = runner._advance(token, fast, fast.length).float()
            configure(model, ())
            try:
                reference = model.decode_step(token.expand(16).contiguous(), standard, validate=False).float()
            finally:
                configure(model, flags)
            rows.append(dict(step=i, **logit_metrics(torch, actual, reference)))
        if not all(row['finite'] for row in rows):
            raise RuntimeError('nonfinite baseline calibration')
        if not bool((fast._next_lengths == standard._next_lengths).all()) or fast.length != standard.length:
            raise RuntimeError('calibration position mismatch')
        return dict(kind='full_model_standard_bf16_vs_frozen_fast', reference_batch=16, steps=steps, rows=rows,
            teacher_tokens=[int(t.item()) for t in tokens], teacher_policy='repeat the measured 32-token reference trace',
            same_initial_cache=True, positions_equal=True,
            limitations=['Shared prefill and attention implementation; not a full FP32 model oracle.',
                         'Controlled teacher tokens; not a complete simulator trajectory.'])
    finally:
        configure(model, flags)
