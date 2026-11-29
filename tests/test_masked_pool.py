"""CPU planner and lifecycle regressions; no CUDA initialization or compilation."""
import itertools
from pathlib import Path
import sys
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT/'src'))
sys.path.insert(0, str(ROOT/'scripts'))
from masked_pool import masked_blocks, MaskedScheduler
from build_masked_qkv import transform
import fixed_pool
import masked_pool
import test_fixed_pool as fixed_tests
from test_fixed_pool import FakeGraph, pointers, snapshot


def all_tree_covers(active, start, width):
    if not any(start <= i < start+width for i in active):
        return [()]
    if width == 1:
        return [((start, width),)]
    return [((start, width),)] + [left+right for left, right in itertools.product(
        all_tree_covers(active, start, width//2),
        all_tree_covers(active, start+width//2, width//2))]


class PlannerTests(unittest.TestCase):
    def test_exhaustive_coverage_and_optimality(self):
        for prices in ({1:1., 2:1.2, 4:1.5, 8:1.9}, {1:1., 2:3., 4:4., 8:8.}):
            for bits in range(256):
                active = {i for i in range(8) if bits & (1 << i)}
                tiles = masked_blocks(active, 8, prices)
                physical = []
                for start, width in tiles:
                    self.assertEqual(start % width, 0)
                    self.assertTrue(0 <= start < start+width <= 8)
                    self.assertTrue(active.intersection(range(start, start+width)))
                    physical.extend(range(start, start+width))
                self.assertEqual(len(physical), len(set(physical)))
                self.assertTrue(active.issubset(physical))
                expected = min(sum(prices[w] for _, w in c) for c in all_tree_covers(active, 0, 8))
                self.assertAlmostEqual(sum(prices[w] for _, w in tiles), expected)

    def test_holes_and_ties(self):
        self.assertEqual(masked_blocks([0,2,3], 4, {1:1,2:1.5,4:2}), [(0,4)])
        self.assertEqual(masked_blocks([0,7], 8, {1:1,2:2,4:3,8:4}), [(0,1),(7,1)])
        self.assertEqual(masked_blocks([0,1], 2, {1:1,2:2}), [(0,1),(1,1)])
        self.assertEqual(masked_blocks([], 64), [])
        self.assertEqual(masked_blocks(range(64), 64), [(0,64)])

    def test_invalid_inputs(self):
        for slots, capacity, prices in [([0,0],8,None), ([8],8,None), ([-1],8,None),
                ([True],8,None), ([],True,None), ([],3,None), ([],8,{1:1}),
                ([],1,{1:float('nan')}), ([],1,{1:0}), ([],1,{1:True})]:
            with self.subTest(slots=slots, capacity=capacity, prices=prices):
                with self.assertRaises(ValueError):
                    masked_blocks(slots,capacity,prices)

    def test_statistics_expose_padding(self):
        scheduler = MaskedScheduler(object(),8)
        scheduler.stats.update(physical_row_steps=8,padding_compute_row_steps=3)
        stats = scheduler.statistics()
        self.assertEqual(stats['physical_row_steps'],8)
        self.assertEqual(stats['padding_rows_executed'],3)
        self.assertEqual(stats['padding_compute_row_steps'],3)
        self.assertEqual(stats['padding_cache_writes'],0)


class SourceTests(unittest.TestCase):
    def test_generated_source_matches_frozen_transformation(self):
        original = (ROOT.parent/'native_batch_continuous_20261128/src/cuda/qkv.cu').read_text()
        result = transform(original)
        archived = ROOT/'reports/masked_pool_draft/qkv_masked.cu'
        self.assertEqual(result, archived.read_text())
        generated = ROOT/'raw/.masked-build/qkv_masked.cu'
        if generated.exists():
            self.assertEqual(result, generated.read_text())
        self.assertEqual(result.count('active[batch] != 0'),1)
        self.assertEqual(result.count('const int32_t* active'),2)
        self.assertIn('raw_key,rotated_q,gates,active,capacity);',result)
        with self.assertRaises(ValueError):
            transform(original.replace('if (threadIdx.x == 0) {','if (threadIdx.x == 1) {'))


class FakeMaskedGraph:
    """CPU surrogate makes the scheduler's actual mask control row mutation."""
    def __init__(self, model, cache, token, active):
        self.cache = cache
        self.restore_bytes = 0
        self.masks = []

    def replay(self, token, active, *, validate=True):
        if FakeGraph.fail_next:
            FakeGraph.fail_next = False
            raise RuntimeError('injected replay failure')
        self.masks.append(active.tolist())
        for row, enabled in enumerate(active.tolist()):
            if not enabled:
                continue
            position = self.cache._next_lengths[row].item()
            for layer in self.cache._layers:
                for name in fixed_pool.FIELDS:
                    getattr(layer, name)[row, position - 1].fill_(token[row].item())
            self.cache._next_lengths[row] += 1
        return token.to(torch.bfloat16).reshape(-1, 1).expand(-1, 3).clone()


class GraphValidationTests(unittest.TestCase):
    def make_graph(self):
        # Exercise the real pre-replay checks without capture, binaries or CUDA.
        graph = masked_pool.MaskedGraph.__new__(masked_pool.MaskedGraph)
        graph.owner = threading.get_ident()
        graph.device, graph.last_stream = torch.device('cpu'), 17
        graph.tokens = torch.tensor([10, 11])
        graph.active = torch.tensor([1, 1], dtype=torch.int32)
        graph.cache = fixed_tests.cache(object(), rows=2)
        graph.graph = SimpleNamespace(replay=Mock())
        graph.output = torch.zeros((2, 3))
        graph.replays = 0
        return graph

    def test_invalid_masks_and_tokens_reject_before_graph_or_input_mutation(self):
        valid_token = torch.tensor([12, 13])
        valid_mask = torch.tensor([1, 0], dtype=torch.int32)
        cases = [
            (valid_token, torch.tensor([0, 0], dtype=torch.int32)),
            (valid_token, torch.tensor([1, 2], dtype=torch.int32)),
            (valid_token, torch.tensor([1, -1], dtype=torch.int32)),
            (valid_token, torch.tensor([1, 0], dtype=torch.int64)),
            (valid_token, torch.tensor([1], dtype=torch.int32)),
            (torch.tensor([-1, 13]), valid_mask),
            (torch.tensor([12, 49152]), valid_mask),
            (torch.tensor([12.0, 13.0]), valid_mask),
        ]
        with patch.object(torch.cuda, 'current_stream', return_value=SimpleNamespace(cuda_stream=17)):
            for token, active in cases:
                graph = self.make_graph()
                original_token, original_mask = graph.tokens.clone(), graph.active.clone()
                with self.subTest(token=token.tolist(), active=active.tolist(), dtype=str(active.dtype)):
                    with self.assertRaises(ValueError):
                        graph.replay(token, active)
                    graph.graph.replay.assert_not_called()
                    self.assertTrue(torch.equal(graph.tokens, original_token))
                    self.assertTrue(torch.equal(graph.active, original_mask))
                    self.assertEqual(graph.replays, 0)

    def test_active_capacity_is_required_but_inactive_capacity_is_not_consumed(self):
        token = torch.tensor([12, 0])
        active = torch.tensor([1, 0], dtype=torch.int32)
        with patch.object(torch.cuda, 'current_stream', return_value=SimpleNamespace(cuda_stream=17)):
            for invalid_length in (0, 17):
                graph = self.make_graph()
                graph.cache._next_lengths[0] = invalid_length
                with self.assertRaisesRegex(ValueError, 'capacity'):
                    graph.replay(token, active)
                graph.graph.replay.assert_not_called()
            graph = self.make_graph()
            graph.cache._next_lengths[1] = 900
            self.assertIs(graph.replay(token, active), graph.output)
            graph.graph.replay.assert_called_once_with()
            self.assertTrue(torch.equal(graph.active, active))
            self.assertEqual(graph.replays, 1)


class MaskedLifecycleTests(fixed_tests.PoolSchedulerTests):
    """Run the established ownership contract through the masked scheduler too."""
    def setUp(self):
        super().setUp()
        self.stack.enter_context(patch.object(fixed_pool, 'PoolScheduler', MaskedScheduler))
        self.stack.enter_context(patch.object(masked_pool, 'MaskedGraph', FakeMaskedGraph))

    def test_reused_tile_updates_masks_and_routes_only_current_outputs(self):
        scheduler = MaskedScheduler(self.model, 4, costs={1: 1., 2: 1., 4: .5})
        paths = [self.path(i, length=i+1, fill=i*10) for i in range(4)]
        generators = [torch.Generator().manual_seed(300+i) for i in range(4)]
        rng_states = [generator.get_state().clone() for generator in generators]
        for path, generator in zip(paths, generators, strict=True):
            path['rng'] = generator
        scheduler.advance(paths, 0)
        address = {p['id']: pointers(p['session']) for p in paths}
        paths[1]['request'] = ('_sample', ())
        paths[2]['request'] = None
        inactive = {i: snapshot(fixed_pool.view(scheduler.slots.storage, i, 1, 0)) for i in (1, 2)}
        output = scheduler.advance(paths, 1)
        self.assertEqual([p['id'] for p, _ in output], [0, 3])
        self.assertEqual([value[0, 0].item() for _, value in output], [20, 23])
        for row, before in inactive.items():
            self.assert_tensors_equal(fixed_pool.view(scheduler.slots.storage, row, 1, 0), before)

        paths[0]['request'] = ('_sample', ())
        session = paths[1]['session']
        paths[1]['request'] = ('_advance', (torch.tensor([91]), session, session.length))
        now_inactive = snapshot(paths[0]['session'])
        output = scheduler.advance(list(reversed(paths)), 2)
        self.assertEqual([p['id'] for p, _ in output], [1, 3])
        self.assertEqual([value[0, 0].item() for _, value in output], [91, 23])
        self.assert_tensors_equal(paths[0]['session'], now_inactive)
        self.assert_tensors_equal(fixed_pool.view(scheduler.slots.storage, 2, 1, 0), inactive[2])
        self.assertEqual(len(scheduler.graphs), 1)
        self.assertEqual(scheduler.graphs[(0, 4)].masks,
                         [[1, 1, 1, 1], [1, 0, 0, 1], [0, 1, 0, 1]])
        for path in paths:
            self.assertEqual(pointers(path['session']), address[path['id']])
        for generator, expected in zip(generators, rng_states, strict=True):
            self.assertTrue(torch.equal(generator.get_state(), expected))
        self.assertEqual([p['session'].length for p in paths], [3, 4, 4, 7])
        self.assertEqual(scheduler.native_row_steps, 8)
        self.assertEqual(scheduler.statistics()['physical_row_steps'], 12)
        self.assertEqual(scheduler.statistics()['padding_compute_row_steps'], 4)

    def test_invalid_ready_layout_does_not_release_other_binding(self):
        scheduler = MaskedScheduler(self.model, 2)
        paths = [self.path(i) for i in range(2)]
        scheduler.advance(paths, 0)
        paths[0]['request'] = None
        session = paths[1]['session']
        paths[1]['request'] = ('_advance', (torch.tensor([1, 2]), session, session.length))
        before = snapshot(scheduler.slots.storage)
        handles = set(scheduler.bound)
        stats = scheduler.statistics()
        with self.assertRaisesRegex(ValueError, 'token layout'):
            scheduler.advance(paths, 1)
        self.assertEqual(set(scheduler.bound), handles)
        self.assertEqual(scheduler.statistics(), stats)
        self.assert_tensors_equal(scheduler.slots.storage, before)


if __name__ == '__main__':
    unittest.main()
