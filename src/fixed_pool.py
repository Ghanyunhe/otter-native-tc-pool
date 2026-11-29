"""Stable KV slots and contiguous, occupied-only CUDA Graph tiles.

Importing this module does not initialize CUDA. Mutable storage is owned by one
scheduler/thread/stream. Sampling and its per-path generators stay with callers.
"""
import copy
import threading
import time
from collections import defaultdict
from contextlib import contextmanager, nullcontext

FIELDS = ('key', 'value', 'raw_key', 'compressed_key', 'compressed_value')
TRANSIENT = ('_graph', '_prefix', '_kv_l2_state', '_swa_stream')


def tensors(cache):
    for layer in cache._layers:
        for name in FIELDS:
            yield getattr(layer, name)
    yield cache._gap
    yield cache._next_lengths


def cache_bytes(cache):
    return sum(t.numel() * t.element_size() for t in tensors(cache))


def view(cache, start, width, length):
    result = copy.copy(cache)
    result._layers = []
    for original in cache._layers:
        layer = copy.copy(original)
        for name in FIELDS:
            setattr(layer, name, getattr(original, name)[start:start + width])
        result._layers.append(layer)
    result._gap = cache._gap[start:start + width]
    result._next_lengths = cache._next_lengths[start:start + width]
    result._length = length
    for name in TRANSIENT:
        setattr(result, name, None)
    return result


def blocks(slots, capacity):
    """Exact aligned dyadic cover: no inactive row is ever executed."""
    if capacity not in (1, 2, 4, 8, 16, 32, 64):
        raise ValueError('unsupported pool capacity')
    ordered = sorted(slots)
    if len(set(ordered)) != len(ordered) or any(type(i) is not int or not 0 <= i < capacity for i in ordered):
        raise ValueError('invalid or duplicate slot')
    ready = set(ordered)
    result = []
    while ready:
        start = min(ready)
        width = 1
        while width * 2 <= capacity and start % (width * 2) == 0 and all(i in ready for i in range(start, start + width * 2)):
            width *= 2
        result.append((start, width))
        ready.difference_update(range(start, start + width))
    return result


class FixedSlots:
    """Generation-checked ownership; CPU tensors can exercise the same code."""
    def __init__(self, storage):
        self.storage = storage
        self.capacity = storage._gap.shape[0]
        if self.capacity not in (1, 2, 4, 8, 16, 32, 64):
            raise ValueError('unsupported slot count')
        self.owner = threading.get_ident()
        self.entries = {}
        self.generations = {}
        self.free = set(range(self.capacity))
        self.copy_bytes = 0

    def check_owner(self):
        if threading.get_ident() != self.owner:
            raise RuntimeError('pool belongs to another thread')

    def lookup(self, handle):
        self.check_owner()
        if handle not in self.entries:
            raise ValueError('stale or unbound slot handle')
        return self.entries[handle]

    def bind(self, handle, session):
        self.check_owner()
        if getattr(session, '_pool_retired', False):
            raise ValueError('retired session cannot be rebound; provide a fresh cache')
        if not isinstance(handle, tuple) or len(handle) != 2 or any(type(x) is not int for x in handle):
            raise ValueError('path identity and generation must be integers')
        identity, generation = handle
        if handle in self.entries or any(h[0] == identity for h in self.entries):
            raise ValueError('path already bound')
        if any(entry['session'] is session for entry in self.entries.values()):
            raise ValueError('session already bound to another path')
        if generation <= self.generations.get(identity, -1):
            raise ValueError('stale generation')
        if not self.free:
            raise ValueError('pool exhausted')
        if session._model is not self.storage._model or session.capacity != self.storage.capacity:
            raise ValueError('cache model/capacity mismatch')
        slot = min(self.free)
        target = view(self.storage, slot, 1, session.length)
        pairs = list(zip(tensors(target), tensors(session), strict=True))
        # Validate the complete transfer before changing any destination tensor.
        if len(target._layers) != len(session._layers) or any(a.shape != b.shape or a.dtype != b.dtype or a.device != b.device for a, b in pairs):
            raise ValueError('cache layout mismatch')
        for a, b in pairs:
            a.copy_(b)
        session.__dict__.update(target.__dict__)
        session._pool_retired = False
        self.entries[handle] = dict(slot=slot, session=session)
        self.generations[identity] = generation
        self.free.remove(slot)
        copied = cache_bytes(target)
        self.copy_bytes += copied
        return slot, copied

    def release(self, handle):
        entry = self.lookup(handle)
        del self.entries[handle]
        self.free.add(entry['slot'])
        entry['session']._pool_retired = True
        # No tensor writes and no live-row compaction on release.
        return entry


@contextmanager
def pool_backend(backend='triton'):
    if backend not in ('native', 'triton'):
        raise ValueError('unknown pool arithmetic backend')
    import torch
    import native16
    import fixed_rows16
    from head_optimization import SharedHead
    from tensorcore_linear import batch_projections
    attention, head = fixed_rows16.attention, native16._head_rows

    def chunked(q, k, v, *, cache_seqlens, **kwargs):
        if q.shape[0] <= 16:
            return attention(q, k, v, cache_seqlens=cache_seqlens, **kwargs)
        return torch.cat([attention(q[i:i+16], k[i:i+16], v[i:i+16],
            cache_seqlens=cache_seqlens[i:i+16], **kwargs) for i in range(0, q.shape[0], 16)])

    class Head:
        def __getitem__(self, grid):
            if not isinstance(grid, tuple) or len(grid) != 2 or grid[0] != 192 or not 1 <= grid[1] <= 64:
                raise ValueError('invalid pool head grid')
            def launch(source, weight, output, **kwargs):
                for i in range(0, grid[1], 16):
                    size = min(16, grid[1] - i)
                    SharedHead()[(192, size)](source[i:i+size], weight, output[i:i+size], **kwargs)
            return launch

    fixed_rows16.attention, native16._head_rows = chunked, Head()
    try:
        with batch_projections(native16, torch, 'triton') if backend == 'triton' else nullcontext():
            yield
    finally:
        fixed_rows16.attention, native16._head_rows = attention, head


class BorrowedGraph:
    """A Graph borrows stable rows; capture restores every mutable cache tensor."""
    def __init__(self, model, cache, token):
        import torch
        import native16
        from native_graph16 import copy_cache
        self.cache, self.model = cache, model
        self.owner = threading.get_ident()
        self.device = token.device
        self.batch = token.numel()
        self.tokens = token.clone()
        self.replays = 0
        current = torch.cuda.current_stream(self.device)
        self.last_stream = current.cuda_stream
        self.stream = torch.cuda.Stream(device=self.device)
        self.graph = torch.cuda.CUDAGraph()
        saved = native16.select(cache, list(range(self.batch)))
        self.restore_bytes = 0
        begun = time.perf_counter()
        self.stream.wait_stream(current)
        try:
            with torch.cuda.stream(self.stream):
                for _ in range(2):
                    copy_cache(cache, saved)
                    self.restore_bytes += cache_bytes(cache)
                    native16.step(model, self.tokens, cache, validate=False)
                copy_cache(cache, saved)
                self.restore_bytes += cache_bytes(cache)
            current.wait_stream(self.stream)
            torch.cuda.synchronize(self.device)
            self.warmup_seconds = time.perf_counter() - begun
            begun = time.perf_counter()
            with torch.cuda.graph(self.graph, stream=self.stream):
                self.output = native16.step(model, self.tokens, cache, validate=False)
            current.wait_stream(self.stream)
            torch.cuda.synchronize(self.device)
            self.capture_seconds = time.perf_counter() - begun
        finally:
            current.wait_stream(self.stream)
            copy_cache(cache, saved)
            self.restore_bytes += cache_bytes(cache)
        self.capture_preserved = all(torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
                                     for a, b in zip(tensors(cache), tensors(saved), strict=True))
        if not self.capture_preserved or cache.length != saved.length:
            raise RuntimeError('Graph capture changed borrowed KV storage')

    def replay(self, token, *, validate=True):
        import torch
        if threading.get_ident() != self.owner or torch.cuda.current_stream(self.device).cuda_stream != self.last_stream:
            raise RuntimeError('graph belongs to another thread/stream')
        if token.shape != self.tokens.shape or token.dtype != torch.long or token.device != self.device:
            raise ValueError('invalid token layout')
        if validate and (bool(((token < 0) | (token >= 49152)).any()) or bool((self.cache._next_lengths > self.cache.capacity).any())):
            raise ValueError('invalid token or exhausted cache')
        self.tokens.copy_(token)
        self.graph.replay()
        self.replays += 1
        return self.output

    def record(self):
        return dict(batch=self.batch, replays=self.replays, warmup_seconds=self.warmup_seconds,
                    capture_seconds=self.capture_seconds, capture_restore_bytes=self.restore_bytes,
                    capture_preserved=self.capture_preserved,
                    owner_thread=self.owner, stream=self.last_stream, mutable_state='borrowed fixed slots; owning stream only')


class PoolScheduler:
    def __init__(self, model, limit, engines=None, record=None, single_step=None):
        if limit not in (1, 2, 4, 8, 16, 32, 64):
            raise ValueError('unsupported pool capacity')
        self.model, self.limit = model, limit
        self.engines = engines if engines is not None else {}
        if any(self.engines.values()):
            raise ValueError('pool requires its own graph collection')
        self.record = record or (lambda row: None)
        self.single_step = single_step
        self.owner = threading.get_ident()
        self.stream = None
        self.slots = None
        self.bound, self.graphs = {}, {}
        self.replays = self.migrations = self.single_steps = self.native_row_steps = 0
        self.actual_batches = defaultdict(int)
        self.poisoned = False
        self.stats = dict(admission_copy_bytes=0, refresh_copy_bytes=0, capture_restore_bytes=0,
                          tail_detach_bytes=0, membership_relocation_bytes=0, captures=0,
                          slot_admissions=0, slot_releases=0, native_singleton_steps=0,
                          allocation_copy_bytes=0)

    def _owner(self):
        if threading.get_ident() != self.owner:
            raise RuntimeError('scheduler belongs to another thread')
        if self.poisoned:
            raise RuntimeError('scheduler poisoned by earlier execution failure')

    def _release(self, handle, iteration):
        self.slots.release(handle)
        self.bound.pop(handle)
        self.stats['slot_releases'] += 1
        self.record(dict(kind='slot_release', path=list(handle), iteration=iteration))

    def advance(self, paths, iteration, exercise=False):
        self._owner()
        import torch
        import native16
        current = torch.cuda.current_stream().cuda_stream
        if self.stream is None:
            self.stream = current
        if current != self.stream:
            raise RuntimeError('pool belongs to another CUDA stream')
        alive = {p['id']: p for p in paths if p['request'] is not None}
        if len(alive) != sum(p['request'] is not None for p in paths):
            raise ValueError('duplicate live path identity')
        sessions = [p['session'] for p in alive.values() if p['session'] is not None]
        if len({id(s) for s in sessions}) != len(sessions):
            raise ValueError('live paths must have independent sessions')
        ready = [p for p in alive.values() if p['request'][0] == '_advance']
        for p in ready:
            session, token = p['session'], p['request'][1][0]
            if getattr(session, '_pool_retired', False):
                raise ValueError('retired path session')
            if session is None or session._model is not self.model or session.length >= session.capacity:
                raise ValueError('invalid model or exhausted path cache')
            if token.shape != (1,) or token.dtype != torch.long or token.device != session._gap.device:
                raise ValueError('invalid path token layout')
        # Refresh replaces the session object before the next scheduling call.
        for handle, entry in list(self.bound.items()):
            p = alive.get(handle[0])
            if p is None or p.get('starts', 0) != handle[1] or p['session'] is not entry['session']:
                self._release(handle, iteration)
        if len(alive) == 1 and len(ready) == 1 and self.single_step is not None:
            p = ready[0]
            handle = (p['id'], p.get('starts', 0))
            if handle in self.bound:
                saved = native16.merge([p['session']])
                self.stats['tail_detach_bytes'] += cache_bytes(saved)
                self._release(handle, iteration)
                p['session'].__dict__.update(saved.__dict__)
                p['session']._pool_retired = False
            try:
                result = self.single_step(p)
            except BaseException:
                self.poisoned = True
                raise
            self.single_steps += 1
            p['kv_advances'] = p.get('kv_advances', 0) + 1
            return [(p, result)]
        if not ready:
            return []
        try:
            if self.slots is None:
                storage = native16.merge([ready[0]['session']] * self.limit)
                self.slots = FixedSlots(storage)
                self.stats['allocation_copy_bytes'] = cache_bytes(storage)
            for p in sorted(ready, key=lambda p: p['id']):
                handle = (p['id'], p.get('starts', 0))
                if handle not in self.bound:
                    refreshed = p['id'] in self.slots.generations
                    slot, copied = self.slots.bind(handle, p['session'])
                    self.bound[handle] = dict(paths=[p], session=p['session'], slot=slot)
                    self.stats['refresh_copy_bytes' if refreshed else 'admission_copy_bytes'] += copied
                    self.stats['slot_admissions'] += 1
                    self.record(dict(kind='slot_bind', path=list(handle), slot=slot,
                                     length=p['session'].length, iteration=iteration))
            by_slot = {self.bound[(p['id'], p.get('starts', 0))]['slot']: p for p in ready}
            outputs = []
            for start, width in blocks(by_slot, self.limit):
                chunk = [by_slot[i] for i in range(start, start + width)]
                token = torch.cat([p['request'][1][0] for p in chunk])
                key = (start, width)
                if key not in self.graphs:
                    borrowed = view(self.slots.storage, start, width, max(p['session'].length for p in chunk))
                    graph = BorrowedGraph(self.model, borrowed, token)
                    self.graphs[key] = graph
                    self.engines.setdefault(width, []).append(graph)
                    self.stats['captures'] += 1
                    self.stats['capture_restore_bytes'] += graph.restore_bytes
                graph = self.graphs[key]
                # Internal tokens come from the checked categorical sampler;
                # public BorrowedGraph.replay validates device indices by default.
                logits = graph.replay(token, validate=False)
                self.replays += 1
                self.actual_batches[width] += 1
                self.native_row_steps += width
                self.stats['native_singleton_steps'] += int(width == 1)
                for row, p in enumerate(chunk):
                    p['session']._length += 1
                    p['kv_advances'] = p.get('kv_advances', 0) + 1
                    outputs.append((p, logits[row:row+1].clone()))
                graph.cache._length = max(p['session'].length for p in chunk)
            return outputs
        except BaseException:
            self.poisoned = True
            raise

    def statistics(self):
        return dict(self.stats, fixed_slots=self.limit, active_slots=len(self.bound),
                    graph_tiles=len(self.graphs), poisoned=self.poisoned,
                    asynchronous_cpu_work=False, padding_rows_executed=0)

    def release(self):
        if threading.get_ident() != self.owner:
            raise RuntimeError('scheduler belongs to another thread')
        for handle in list(self.bound):
            self._release(handle, -1)
        self.graphs.clear()
        self.engines.clear()
        self.slots = None
