"""Masked fixed-slot tiles: inactive rows compute scratch values but never write KV."""
import copy
import ctypes as C
import hashlib
import json
import math
from pathlib import Path
import threading
import time
from contextlib import contextmanager
from functools import lru_cache

from fixed_pool import PoolScheduler, FixedSlots, cache_bytes, tensors, view

# B16/B32/B64 come from the guarded context4096 screening proxy; smaller
# values are scheduling estimates, not independently measured performance.
DEFAULT_COSTS = {1: 1.10, 2: 1.20, 4: 1.35, 8: 1.70, 16: 2.71, 32: 3.35, 64: 4.60}


@lru_cache(maxsize=256)
def _cover(bits, capacity, costs):
    price = dict(costs)
    def choose(start, width):
        if not ((bits >> start) & ((1 << width) - 1)):
            return 0.0, ()
        if width == 1:
            return price[1], ((start, 1),)
        half = width // 2
        left_cost, left = choose(start, half)
        right_cost, right = choose(start + half, half)
        if price[width] < left_cost + right_cost:
            return price[width], ((start, width),)
        return left_cost + right_cost, left + right
    return choose(0, capacity)[1]


def masked_blocks(slots, capacity, costs=None):
    if type(capacity) is not int or capacity not in (1, 2, 4, 8, 16, 32, 64):
        raise ValueError('unsupported pool capacity')
    slots = list(slots)
    if len(set(slots)) != len(slots) or any(type(i) is not int or not 0 <= i < capacity for i in slots):
        raise ValueError('invalid or duplicate slot')
    prices = DEFAULT_COSTS if costs is None else costs
    widths = [1 << i for i in range(capacity.bit_length())]
    if any(w not in prices or isinstance(prices[w], bool) or not math.isfinite(prices[w]) or prices[w] <= 0 for w in widths):
        raise ValueError('finite positive scheduling costs required')
    return list(_cover(sum(1 << i for i in slots), capacity, tuple((w, float(prices[w])) for w in widths)))


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_qkv():
    """Only an explicitly compiled, hash-bound local binary may be loaded."""
    import fixed_pool
    root = Path(fixed_pool.__file__).resolve().parents[1]
    directory = root/'raw/.masked-build'
    record = json.loads((directory/'build.json').read_text())
    binary, source = directory/'qkv_masked.so', directory/'qkv_masked.cu'
    if (record.get('status') != 'compiled' or record.get('returncode') != 0
            or Path(record.get('binary', '')).resolve() != binary.resolve()
            or binary.is_symlink() or source.is_symlink()
            or _digest(binary) != record['binary_sha256'] or _digest(source) != record['generated_sha256']):
        raise ValueError('masked QKV binary/source receipt mismatch')
    library = C.CDLL(str(binary))
    function = library.masked_qkv_launch
    function.argtypes = [C.c_void_p]*15 + [C.c_int64, C.c_int, C.c_void_p]
    function.restype = C.c_int
    library.masked_qkv_abi_version.restype = C.c_int
    if library.masked_qkv_abi_version() != 1:
        raise ValueError('masked QKV ABI mismatch')
    return library, function, record


@contextmanager
def qkv_mask(native, torch, active, function):
    """Bind the private mask address only while constructing this graph."""
    original = native.launch
    def launch(name, values, batch, capacity=None):
        if name != 'qkv':
            return original(name, values, batch, capacity)
        if (len(values) != 14 or active.shape != (batch,) or active.dtype != torch.int32
                or not active.is_cuda or not active.is_contiguous() or active.device != values[0].device
                or capacity != 16384):
            raise ValueError('invalid masked QKV launch layout')
        arguments = [C.c_void_p(t.data_ptr()) for t in values]
        result = function(*arguments, C.c_void_p(active.data_ptr()), capacity, batch,
                          C.c_void_p(torch.cuda.current_stream(active.device).cuda_stream))
        if result:
            raise RuntimeError('masked QKV launch failed: CUDA error '+str(result))
        native.DISPATCHES.append(dict(kernel='masked_qkv', batch=batch, grid_y=batch))
    native.launch = launch
    try:
        yield
    finally:
        native.launch = original


class MaskedGraph:
    def __init__(self, model, cache, token, active):
        import torch
        import native16
        from native_graph16 import copy_cache
        if (token.ndim != 1 or token.dtype != torch.long or not token.is_cuda
                or token.device != cache._gap.device or token.numel() != cache._gap.shape[0]
                or active.shape != token.shape or active.dtype != torch.int32
                or active.device != token.device or not active.is_contiguous()):
            raise ValueError('invalid capture token/mask layout')
        if (not model.blocks or any(block.attn.kernel_size <= 1 for block in model.blocks)):
            raise ValueError('inactive length1 requires compression kernel_size > 1')
        if (bool(((active != 0) & (active != 1)).any()) or not bool(active.any())
                or bool(((token < 0) | (token >= 49152)).any())
                or bool(((active != 0) & ((cache._next_lengths > cache.capacity) | (cache._next_lengths < 1))).any())):
            raise ValueError('invalid capture mask, token or active capacity')
        self.cache, self.model = cache, model
        self.owner = threading.get_ident()
        self.device, self.batch = token.device, token.numel()
        self.tokens, self.active = token.clone(), active.clone()
        self.replays = 0
        self.work_lengths = cache._next_lengths.clone()
        self.compute_cache = copy.copy(cache)
        self.compute_cache._next_lengths = self.work_lengths
        self.library, function, self.build_record = load_qkv()
        current = torch.cuda.current_stream(self.device)
        self.last_stream = current.cuda_stream
        self.stream = torch.cuda.Stream(device=self.device)
        self.graph = torch.cuda.CUDAGraph()
        saved = native16.select(cache, list(range(self.batch)))
        self.restore_bytes = 0
        begun = time.perf_counter()

        def step():
            selected = self.active != 0
            self.work_lengths.copy_(torch.where(selected, cache._next_lengths, 1))
            logits = native16.step(model, self.tokens, self.compute_cache, validate=False)
            cache._next_lengths.copy_(torch.where(selected, self.work_lengths, cache._next_lengths))
            return logits

        self.stream.wait_stream(current)
        try:
            with qkv_mask(native16, torch, self.active, function):
                with torch.cuda.stream(self.stream):
                    for _ in range(2):
                        copy_cache(cache, saved)
                        self.restore_bytes += cache_bytes(cache)
                        step()
                    copy_cache(cache, saved)
                    self.restore_bytes += cache_bytes(cache)
                current.wait_stream(self.stream)
                torch.cuda.synchronize(self.device)
                self.warmup_seconds = time.perf_counter()-begun
                begun = time.perf_counter()
                with torch.cuda.graph(self.graph, stream=self.stream):
                    self.output = step()
                current.wait_stream(self.stream)
                torch.cuda.synchronize(self.device)
                self.capture_seconds = time.perf_counter()-begun
        finally:
            current.wait_stream(self.stream)
            copy_cache(cache, saved)
            self.restore_bytes += cache_bytes(cache)
            self.compute_cache._length = cache.length
        self.capture_preserved = all(torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
                                     for a,b in zip(tensors(cache),tensors(saved),strict=True))
        if not self.capture_preserved or cache.length != saved.length:
            raise RuntimeError('masked Graph capture changed persistent cache')

    def replay(self, token, active, *, validate=True):
        import torch
        if threading.get_ident() != self.owner or torch.cuda.current_stream(self.device).cuda_stream != self.last_stream:
            raise RuntimeError('graph belongs to another thread/stream')
        if token.shape != self.tokens.shape or token.dtype != torch.long or token.device != self.device:
            raise ValueError('invalid masked token layout')
        if active.shape != self.active.shape or active.dtype != torch.int32 or active.device != self.device:
            raise ValueError('invalid active mask layout')
        if validate:
            if (bool(((active != 0) & (active != 1)).any()) or not bool(active.any())
                    or bool(((token < 0) | (token >= 49152)).any())
                    or bool(((active != 0) & ((self.cache._next_lengths > self.cache.capacity) | (self.cache._next_lengths < 1))).any())):
                raise ValueError('invalid active mask, token or active capacity')
        self.tokens.copy_(token)
        self.active.copy_(active)
        self.graph.replay()
        self.replays += 1
        return self.output

    def record(self):
        return dict(batch=self.batch,replays=self.replays,warmup_seconds=self.warmup_seconds,
                    capture_seconds=self.capture_seconds,capture_restore_bytes=self.restore_bytes,
                    capture_preserved=self.capture_preserved,owner_thread=self.owner,stream=self.last_stream,
                    qkv_binary_sha256=self.build_record['binary_sha256'],
                    mutable_state='masked borrowed fixed slots; private work lengths; owning stream only')


class MaskedScheduler(PoolScheduler):
    def __init__(self, model, limit, engines=None, record=None, single_step=None, costs=None):
        super().__init__(model,limit,engines,record,single_step)
        self.costs = dict(DEFAULT_COSTS if costs is None else costs)
        masked_blocks([],limit,self.costs)
        self.stats.update(physical_row_steps=0, padding_compute_row_steps=0,
                          padding_cache_writes=0, masked_graph_replays=0)

    def statistics(self):
        result = super().statistics()
        result['padding_rows_executed'] = self.stats['padding_compute_row_steps']
        result['padding_semantics'] = 'scratch arithmetic executes; inactive KV/gap/position values unchanged'
        result['tile_cost_estimates_ms'] = dict(self.costs)
        return result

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
            for start, width in masked_blocks(by_slot, self.limit, self.costs):
                chunk = [(i-start, by_slot[i]) for i in range(start, start + width) if i in by_slot]
                zero = torch.zeros_like(chunk[0][1]['request'][1][0])
                token = torch.cat([by_slot[i]['request'][1][0] if i in by_slot else zero for i in range(start,start+width)])
                active = torch.tensor([int(i in by_slot) for i in range(start,start+width)], device=token.device, dtype=torch.int32)
                key = (start, width)
                if key not in self.graphs:
                    borrowed = view(self.slots.storage, start, width, max(p['session'].length for _, p in chunk))
                    graph = MaskedGraph(self.model, borrowed, token, active)
                    self.graphs[key] = graph
                    self.engines.setdefault(width, []).append(graph)
                    self.stats['captures'] += 1
                    self.stats['capture_restore_bytes'] += graph.restore_bytes
                graph = self.graphs[key]
                # Internal tokens come from the checked categorical sampler;
                # public BorrowedGraph.replay validates device indices by default.
                logits = graph.replay(token, active, validate=False)
                self.replays += 1
                self.actual_batches[width] += 1
                self.native_row_steps += len(chunk)
                self.stats['physical_row_steps'] += width
                self.stats['padding_compute_row_steps'] += width-len(chunk)
                self.stats['masked_graph_replays'] += 1
                self.stats['native_singleton_steps'] += int(width == 1)
                for row, p in chunk:
                    p['session']._length += 1
                    p['kv_advances'] = p.get('kv_advances', 0) + 1
                    outputs.append((p, logits[row:row+1].clone()))
                graph.cache._length = max(p['session'].length for _, p in chunk)
            return outputs
        except BaseException:
            self.poisoned = True
            raise
