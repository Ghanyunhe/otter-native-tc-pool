"""Reject incomplete or corrupted raw candidate evidence, regardless of status."""
import copy
import json
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from verify_delivery import require_tensorcore_short


class TensorCoreEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result=json.loads((ROOT/'raw/tensorcore-triton-v2/candidate-results.json').read_text())
        cls.limits=json.loads((ROOT/'reports/numerical-contract.json').read_text())['logits']

    def test_real_screen(self):
        require_tensorcore_short(self.result,self.limits)

    def test_corrupt_screen_is_rejected(self):
        for defect in ('cache','boundary','ptx','steps','nan'):
            with self.subTest(defect=defect):
                x=copy.deepcopy(self.result)
                if defect=='cache':x['checks'][0]['cache']['nonalias']=False
                elif defect=='boundary':x['boundaries'][0]['invalid_rejections'][0]=False
                elif defect=='ptx':x['primitives'][-1]['tensorcore_ptx']=False
                elif defect=='steps':x['checks'][0]['rows'].pop()
                else:x['checks'][0]['rows'][0]['nrmse']=float('nan')
                with self.assertRaises(ValueError):require_tensorcore_short(x,self.limits)
