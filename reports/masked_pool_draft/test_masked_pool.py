"""CPU-only draft tests; no CUDA initialization or compilation."""
import itertools
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'src'))
sys.path.insert(0, str(HERE))
from masked_pool import masked_blocks, MaskedScheduler
from build_masked_qkv import transform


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
        self.assertEqual(result,(HERE/'qkv_masked.cu').read_text())
        self.assertEqual(result.count('active[batch] != 0'),1)
        self.assertEqual(result.count('const int32_t* active'),2)
        self.assertIn('raw_key,rotated_q,gates,active,capacity);',result)
        with self.assertRaises(ValueError):
            transform(original.replace('if (threadIdx.x == 0) {','if (threadIdx.x == 1) {'))


if __name__ == '__main__':
    unittest.main()
