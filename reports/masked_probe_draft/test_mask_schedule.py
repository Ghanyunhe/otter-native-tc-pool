"""CPU validation of sparse probe coverage; importing probe must not load CUDA."""
import importlib.util
from pathlib import Path
import unittest

spec=importlib.util.spec_from_file_location('draft_probe',Path(__file__).with_name('masked_pool_probe.py'))
probe=importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)

class MaskScheduleTests(unittest.TestCase):
    def test_changing_masks_and_compression_crossings(self):
        masks=[probe.mask_bits(i) for i in range(256)]
        self.assertTrue(all(0 < m < 65535 for m in masks))
        self.assertTrue(all(a != b for a,b in zip(masks,masks[1:])))
        self.assertTrue(any(m.bit_count()==2 for m in masks))
        self.assertTrue(any(m.bit_count()==15 for m in masks))
        for row in range(16):
            advances=sum(bool(m & (1<<row)) for m in masks)
            self.assertGreaterEqual(advances,64)
            self.assertLess(advances,256)
        self.assertGreater(len(set(masks)),16)

if __name__=='__main__': unittest.main()
