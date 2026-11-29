"""CPU ownership regressions; these do not establish CUDA numerical correctness."""
import copy
import sys
import threading
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import fixed_pool as pool


class Cache:
    @property
    def length(self):
        return self._length

    @property
    def capacity(self):
        return self._capacity


def cache(model, rows=1, length=2, fill=0):
    value = Cache()
    value._model, value._capacity, value._length = model, 16, length
    value._layers = [SimpleNamespace(**{
        name: torch.full((rows, 16, 1, 2), fill + layer * 10 + index,
                         dtype=torch.bfloat16)
        for index, name in enumerate(pool.FIELDS)}) for layer in range(2)]
    value._gap = torch.full((rows, 2), fill + 30, dtype=torch.bfloat16)
    value._next_lengths = torch.full((rows,), length + 1, dtype=torch.int32)
    for name in pool.TRANSIENT:
        setattr(value, name, object())
    return value


def merge(caches):
    result = copy.copy(caches[0])
    result._layers = []
    for layers in zip(*(c._layers for c in caches), strict=True):
        result._layers.append(SimpleNamespace(**{
            name: torch.cat([getattr(layer, name) for layer in layers])
            for name in pool.FIELDS}))
    result._gap = torch.cat([c._gap for c in caches])
    result._next_lengths = torch.cat([c._next_lengths for c in caches])
    result._length = max(c.length for c in caches)
    for name in pool.TRANSIENT:
        setattr(result, name, None)
    return result


def snapshot(value):
    return [t.clone() for t in pool.tensors(value)]


def pointers(value):
    return [t.data_ptr() for t in pool.tensors(value)]


class FixedSlotsTests(unittest.TestCase):
    def assert_tensors_equal(self, actual, expected):
        for index, (a, b) in enumerate(zip(pool.tensors(actual), expected, strict=True)):
            self.assertTrue(torch.equal(a.view(torch.uint8), b.view(torch.uint8)), index)

    def test_admit_release_reuse_preserves_other_rows_and_addresses(self):
        model = object()
        backing = cache(model, rows=4, fill=-20)
        slots = pool.FixedSlots(backing)
        backing_pointers = pointers(backing)
        untouched = snapshot(pool.view(backing, 1, 3, 2))
        first = cache(model, fill=3)
        expected = snapshot(first)
        first_original_pointers = pointers(first)
        slot, copied = slots.bind((10, 1), first)
        self.assertEqual(slot, 0)
        self.assertEqual(copied, pool.cache_bytes(first))
        self.assert_tensors_equal(first, expected)
        self.assertEqual(pointers(first), backing_pointers)
        self.assertNotEqual(pointers(first), first_original_pointers)
        self.assert_tensors_equal(pool.view(backing, 1, 3, 2), untouched)
        self.assertTrue(all(getattr(first, name) is None for name in pool.TRANSIENT))

        second = cache(model, length=5, fill=13)
        slots.bind((20, 1), second)
        second_pointers = pointers(second)
        second_expected = snapshot(second)
        entire_before_release = snapshot(backing)
        slots.release((10, 1))
        self.assertTrue(first._pool_retired)
        self.assert_tensors_equal(backing, entire_before_release)
        replacement = cache(model, length=1, fill=42)
        self.assertEqual(slots.bind((30, 1), replacement)[0], 0)
        self.assertEqual(pointers(backing), backing_pointers)
        self.assertEqual(pointers(second), second_pointers)
        self.assert_tensors_equal(second, second_expected)
        with self.assertRaisesRegex(ValueError, 'stale'):
            slots.lookup((10, 1))

    def test_generation_duplicate_and_exhaustion_rejections_are_nonmutating(self):
        model = object()
        slots = pool.FixedSlots(cache(model, rows=2))
        slots.bind((7, 1), cache(model, fill=10))
        before = snapshot(slots.storage)
        for handle in ((7, 1), (7, 2), (True, 1), ('7', 1)):
            with self.assertRaises(ValueError):
                slots.bind(handle, cache(model, fill=99))
            self.assert_tensors_equal(slots.storage, before)
        slots.release((7, 1))
        for generation in (0, 1):
            with self.assertRaisesRegex(ValueError, 'stale'):
                slots.bind((7, generation), cache(model))
        self.assertEqual(slots.bind((7, 2), cache(model))[0], 0)
        slots.bind((8, 1), cache(model))
        before = snapshot(slots.storage)
        with self.assertRaisesRegex(ValueError, 'exhausted'):
            slots.bind((9, 1), cache(model))
        self.assert_tensors_equal(slots.storage, before)
        slots.release((7, 2))
        with self.assertRaisesRegex(ValueError, 'stale'):
            slots.release((7, 2))

    def test_all_layout_checks_precede_first_copy(self):
        model = object()
        slots = pool.FixedSlots(cache(model, rows=2, fill=9))
        for mutate in (
            lambda c: setattr(c, '_model', object()),
            lambda c: setattr(c, '_capacity', 32),
            lambda c: setattr(c, '_next_lengths', c._next_lengths.to(torch.int64)),
            lambda c: setattr(c._layers[-1], 'compressed_value', torch.zeros((1, 15, 1, 2), dtype=torch.bfloat16)),
            lambda c: c._layers.pop(),
        ):
            incoming = cache(model, fill=77)
            mutate(incoming)
            before = snapshot(slots.storage)
            with self.assertRaises(ValueError):
                slots.bind((1, 1), incoming)
            self.assert_tensors_equal(slots.storage, before)
            self.assertEqual(slots.entries, {})
            self.assertEqual(slots.free, {0, 1})
            self.assertEqual(slots.copy_bytes, 0)

    def test_slot_ownership_rejects_other_thread(self):
        model = object()
        slots = pool.FixedSlots(cache(model, rows=2))
        slots.bind((1, 1), cache(model))
        errors = []
        def run():
            for action in (lambda: slots.lookup((1, 1)), lambda: slots.release((1, 1)),
                           lambda: slots.bind((2, 1), cache(model))):
                try:
                    action()
                except RuntimeError as error:
                    errors.append(str(error))
        thread = threading.Thread(target=run)
        thread.start(); thread.join()
        self.assertEqual(len(errors), 3)
        self.assertEqual(set(slots.entries), {(1, 1)})

    def test_same_session_cannot_be_owned_by_two_paths(self):
        model = object()
        slots = pool.FixedSlots(cache(model, rows=2))
        session = cache(model, fill=12)
        slots.bind((1, 1), session)
        before, address = snapshot(slots.storage), pointers(session)
        with self.assertRaises(ValueError):
            slots.bind((2, 1), session)
        self.assert_tensors_equal(slots.storage, before)
        self.assertEqual(pointers(session), address)
        self.assertEqual(set(slots.entries), {(1, 1)})

    def test_retired_session_cannot_rebind_foreign_reused_slot(self):
        model = object()
        slots = pool.FixedSlots(cache(model, rows=2))
        retired = cache(model, length=2, fill=10)
        self.assertEqual(slots.bind((1, 1), retired)[0], 0)
        slots.release((1, 1))
        current = cache(model, length=5, fill=40)
        self.assertEqual(slots.bind((2, 1), current)[0], 0)
        # The stale object still aliases slot zero, now owned by another path.
        self.assertEqual(pointers(retired), pointers(current))
        self.assertNotEqual(retired.length, current.length)
        before = snapshot(slots.storage)
        copied = slots.copy_bytes
        address = pointers(current)
        with self.assertRaisesRegex(ValueError, 'retired'):
            slots.bind((1, 2), retired)
        self.assert_tensors_equal(slots.storage, before)
        self.assertEqual(pointers(current), address)
        self.assertEqual(current.length, 5)
        self.assertEqual(slots.copy_bytes, copied)
        self.assertEqual(set(slots.entries), {(2, 1)})
        self.assertEqual(slots.generations, {1: 1, 2: 1})
        self.assertEqual(slots.free, {1})
        self.assertTrue(retired._pool_retired)

    def test_every_eight_slot_occupancy_has_an_exact_order_independent_cover(self):
        for mask in range(256):
            slots = [i for i in range(8) if mask & (1 << i)]
            blocks = pool.blocks(slots, 8)
            self.assertEqual(blocks, pool.blocks(list(reversed(slots)), 8))
            actual = []
            for start, width in blocks:
                self.assertEqual(width & (width - 1), 0)
                self.assertEqual(start % width, 0)
                actual.extend(range(start, start + width))
            self.assertEqual(actual, slots)
        self.assertEqual(pool.blocks(range(64), 64), [(0, 64)])
        self.assertEqual(pool.blocks([0, 2, 3, 7], 8), [(0, 1), (2, 2), (7, 1)])
        for slots, capacity in (([0, 0], 8), ([-1], 8), ([8], 8), ([True], 8), ([0], 3)):
            with self.assertRaises(ValueError):
                pool.blocks(slots, capacity)


class FakeGraph:
    """CPU surrogate mutates exactly the selected rows using device positions."""
    fail_next = False

    def __init__(self, model, cache, token):
        self.cache = cache
        self.restore_bytes = 0

    def replay(self, token, *, validate=True):
        if type(self).fail_next:
            type(self).fail_next = False
            raise RuntimeError('injected replay failure')
        for row, position in enumerate(self.cache._next_lengths.tolist()):
            for layer in self.cache._layers:
                for name in pool.FIELDS:
                    getattr(layer, name)[row, position - 1].fill_(token[row].item())
        self.cache._next_lengths.add_(1)
        return token.to(torch.bfloat16).reshape(-1, 1).expand(-1, 3).clone()


class PoolSchedulerTests(unittest.TestCase):
    assert_tensors_equal = FixedSlotsTests.assert_tensors_equal

    def setUp(self):
        self.model = object()
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stream = SimpleNamespace(cuda_stream=17)
        self.stack.enter_context(patch.object(torch.cuda, 'current_stream', lambda *args: self.stream))
        self.stack.enter_context(patch.dict(sys.modules, {'native16': SimpleNamespace(merge=merge)}))
        self.stack.enter_context(patch.object(pool, 'BorrowedGraph', FakeGraph))
        FakeGraph.fail_next = False

    def path(self, identity, *, length=2, fill=0):
        session = cache(self.model, length=length, fill=fill)
        return dict(id=identity, starts=1, session=session,
                    request=('_advance', (torch.tensor([identity + 20]), session, length)))

    def test_reordering_never_relocates_or_recopies_live_slots(self):
        scheduler = pool.PoolScheduler(self.model, 4)
        paths = [self.path(i, length=i + 1, fill=i) for i in range(4)]
        scheduler.advance(paths, 0)
        addresses = {p['id']: pointers(p['session']) for p in paths}
        copied = scheduler.slots.copy_bytes
        output = scheduler.advance(list(reversed(paths)), 1)
        self.assertEqual({p['id'] for p, _ in output}, set(range(4)))
        self.assertEqual(scheduler.slots.copy_bytes, copied)
        for p in paths:
            self.assertEqual(pointers(p['session']), addresses[p['id']])
            self.assertEqual(p['session'].length, p['id'] + 3)
            self.assertEqual(p['session']._next_lengths.item(), p['session'].length + 1)
        self.assertEqual(scheduler.statistics()['membership_relocation_bytes'], 0)

    def test_nonready_holes_leave_every_tensor_and_length_untouched(self):
        scheduler = pool.PoolScheduler(self.model, 4)
        paths = [self.path(i) for i in range(4)]
        scheduler.advance(paths, 0)
        paths[1]['request'] = ('_sample', ())
        paths[3]['request'] = None
        inactive = {i: snapshot(pool.view(scheduler.slots.storage, i, 1, 0)) for i in (1, 3)}
        inactive_length = paths[1]['session'].length
        output = scheduler.advance(paths, 1)
        self.assertEqual([p['id'] for p, _ in output], [0, 2])
        for i, expected in inactive.items():
            self.assert_tensors_equal(pool.view(scheduler.slots.storage, i, 1, 0), expected)
        self.assertEqual(paths[1]['session'].length, inactive_length)
        self.assertEqual(set(scheduler.bound), {(0, 1), (1, 1), (2, 1)})
        new = self.path(10, fill=60)
        scheduler.advance(paths + [new], 2)
        self.assertEqual(scheduler.bound[(10, 1)]['slot'], 3)
        self.assertEqual(scheduler.statistics()['membership_relocation_bytes'], 0)

    def test_refresh_replaces_the_bound_session_not_the_new_session(self):
        scheduler = pool.PoolScheduler(self.model, 2)
        paths = [self.path(i) for i in range(2)]
        scheduler.advance(paths, 0)
        old = paths[0]['session']
        other_address = pointers(paths[1]['session'])
        replacement = cache(self.model, length=7, fill=40)
        paths[0].update(session=replacement, starts=2)
        paths[0]['request'] = ('_advance', (torch.tensor([88]), replacement, 7))
        scheduler.advance(paths, 1)
        self.assertTrue(old._pool_retired)
        self.assertFalse(replacement._pool_retired)
        self.assertIs(scheduler.bound[(0, 2)]['session'], replacement)
        self.assertNotIn((0, 1), scheduler.bound)
        self.assertEqual(replacement.length, 8)
        self.assertEqual(replacement._next_lengths.item(), 9)
        self.assertEqual(pointers(paths[1]['session']), other_address)
        self.assertEqual(scheduler.statistics()['refresh_copy_bytes'], pool.cache_bytes(replacement))

    def test_replacing_session_without_new_generation_fails_closed(self):
        scheduler = pool.PoolScheduler(self.model, 2)
        paths = [self.path(i) for i in range(2)]
        scheduler.advance(paths, 0)
        paths[0]['session'] = cache(self.model)
        with self.assertRaisesRegex(ValueError, 'stale generation'):
            scheduler.advance(paths, 1)
        self.assertTrue(scheduler.poisoned)
        with self.assertRaisesRegex(RuntimeError, 'poisoned'):
            scheduler.advance(paths, 2)

    def test_replay_error_poisoning_and_cleanup(self):
        scheduler = pool.PoolScheduler(self.model, 2)
        paths = [self.path(i) for i in range(2)]
        FakeGraph.fail_next = True
        with self.assertRaisesRegex(RuntimeError, 'injected replay failure'):
            scheduler.advance(paths, 0)
        self.assertTrue(scheduler.poisoned)
        with self.assertRaisesRegex(RuntimeError, 'poisoned'):
            scheduler.advance(paths, 1)
        scheduler.release()
        self.assertEqual(scheduler.bound, {})
        self.assertEqual(scheduler.graphs, {})
        self.assertTrue(all(p['session']._pool_retired for p in paths))

    def test_exhausted_capacity_and_wrong_stream_fail_before_mutation(self):
        scheduler = pool.PoolScheduler(self.model, 2)
        paths = [self.path(i) for i in range(2)]
        scheduler.advance(paths, 0)
        before = snapshot(scheduler.slots.storage)
        self.stream.cuda_stream = 99
        with self.assertRaisesRegex(RuntimeError, 'another CUDA stream'):
            scheduler.advance(paths, 1)
        self.assert_tensors_equal(scheduler.slots.storage, before)
        self.stream.cuda_stream = 17
        paths[0]['session']._length = paths[0]['session'].capacity
        with self.assertRaisesRegex(ValueError, 'exhausted'):
            scheduler.advance(paths, 1)
        self.assert_tensors_equal(scheduler.slots.storage, before)

    def test_duplicate_session_is_rejected_before_admission(self):
        scheduler = pool.PoolScheduler(self.model, 2)
        paths = [self.path(i) for i in range(2)]
        paths[1]['session'] = paths[0]['session']
        with self.assertRaises(ValueError):
            scheduler.advance(paths, 0)
        self.assertEqual(scheduler.bound, {})
        self.assertIsNone(scheduler.slots)

    def test_retired_ready_session_is_rejected_before_any_binding_mutation(self):
        scheduler = pool.PoolScheduler(self.model, 4)
        retired, keeper = self.path(0, fill=10), self.path(1, fill=20)
        scheduler.advance([retired, keeper], 0)
        old_session = retired['session']
        retired['request'] = None
        current = self.path(2, length=5, fill=40)
        scheduler.advance([retired, keeper, current], 1)
        self.assertEqual(scheduler.bound[(2, 1)]['slot'], 0)
        self.assertEqual(pointers(old_session), pointers(current['session']))
        self.assertTrue(old_session._pool_retired)

        retired.update(starts=2, request=('_advance', (torch.tensor([99]), old_session, old_session.length)))
        # This finished binding must also remain untouched until all ready
        # inputs pass prevalidation; otherwise an invalid call partly releases.
        keeper['request'] = None
        before = snapshot(scheduler.slots.storage)
        handles = set(scheduler.bound)
        addresses = {handle: pointers(entry['session']) for handle, entry in scheduler.bound.items()}
        statistics = scheduler.statistics()
        copied, replays = scheduler.slots.copy_bytes, scheduler.replays
        with self.assertRaisesRegex(ValueError, 'retired'):
            scheduler.advance([retired, keeper, current], 2)
        self.assert_tensors_equal(scheduler.slots.storage, before)
        self.assertEqual(set(scheduler.bound), handles)
        self.assertEqual(scheduler.statistics(), statistics)
        self.assertEqual(scheduler.slots.copy_bytes, copied)
        self.assertEqual(scheduler.replays, replays)
        for handle, entry in scheduler.bound.items():
            self.assertEqual(pointers(entry['session']), addresses[handle])
            self.assertFalse(entry['session']._pool_retired)

    def test_scheduler_rejects_other_thread_before_execution(self):
        scheduler = pool.PoolScheduler(self.model, 2)
        paths = [self.path(i) for i in range(2)]
        errors = []
        def run():
            for action in (lambda: scheduler.advance(paths, 0), scheduler.release):
                try:
                    action()
                except RuntimeError as error:
                    errors.append(str(error))
        thread = threading.Thread(target=run)
        thread.start(); thread.join()
        self.assertEqual(len(errors), 2)
        self.assertIsNone(scheduler.slots)

    def test_last_path_detaches_once_and_does_not_mutate_retired_pool_rows(self):
        calls = []
        def single(p):
            calls.append(p['id'])
            p['session']._layers[0].key.add_(1)
            p['session']._length += 1
            p['session']._next_lengths.add_(1)
            return torch.ones((1, 3))
        scheduler = pool.PoolScheduler(self.model, 2, single_step=single)
        paths = [self.path(i) for i in range(2)]
        scheduler.advance(paths, 0)
        backing = scheduler.slots.storage
        before = snapshot(backing)
        pool_address = pointers(paths[0]['session'])
        paths[1]['request'] = None
        scheduler.advance(paths, 1)
        detached_address = pointers(paths[0]['session'])
        self.assertNotEqual(detached_address, pool_address)
        self.assert_tensors_equal(backing, before)
        copied = scheduler.statistics()['tail_detach_bytes']
        scheduler.advance(paths, 2)
        self.assertEqual(pointers(paths[0]['session']), detached_address)
        self.assertEqual(scheduler.statistics()['tail_detach_bytes'], copied)
        self.assertEqual(copied, pool.cache_bytes(paths[0]['session']))
        self.assertEqual(calls, [0, 0])
        self.assertEqual(scheduler.single_steps, 2)
        self.assertEqual(scheduler.bound, {})


if __name__ == '__main__':
    unittest.main()
