"""Lightweight provenance tests; production source remains frozen during GPU runs."""
import ast
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


evaluate = module('draft_evaluate', Path(__file__).with_name('evaluate_results.py'))
fixtures = module('original_fixtures', ROOT / 'tests/test_evaluate_results.py')
# Draft is deliberately promotion-ready for scripts/, so use production constants here.
for name in ('ROOT', 'FROZEN', 'MANIFEST', 'IC_DEPENDENCIES'):
    setattr(evaluate, name, getattr(fixtures.evaluate, name))


class RoleBindingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original, cls.identity = evaluate.load_original()

    def report(self, root, reverse=False):
        baseline, manifest = fixtures.fixture(root, 'baseline')
        candidate, _ = fixtures.fixture(root, 'candidate', reverse=True)
        noise, _ = fixtures.fixture(root, 'noise', seed_offset=10000)
        output = root / ('reversed.json' if reverse else 'report.json')
        argv = ['evaluate', '--baseline', str(candidate if reverse else baseline),
                '--candidate', str(baseline if reverse else candidate),
                '--noise-reference', str(noise), '--manifest', str(manifest), '--output', str(output)]
        with patch.object(sys, 'argv', argv), patch.object(evaluate, 'load_original', return_value=(self.original, self.identity)):
            self.assertEqual(evaluate.main(), 0)
        return json.loads(output.read_text())

    def test_files_and_sources_are_bound_to_explicit_roles(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = self.report(root)
            self.assertEqual(report['arm_binding_version'], 1)
            self.assertEqual(set(report['arm_bindings']), {'baseline', 'candidate', 'reference_noise'})
            for role, name in [('baseline', 'baseline'), ('candidate', 'candidate'), ('reference_noise', 'noise')]:
                binding = report['arm_bindings'][role]
                self.assertEqual(binding['directory'], str(root / name))
                self.assertEqual(binding['repeat'], 1)
                for field, suffix in [('inputs', 'inputs.json'), ('result', 'repeat-1/result.json'), ('trajectories', 'repeat-1/trajectories.json')]:
                    path = str(root / name / suffix)
                    self.assertEqual(binding[field], {'path': path, 'sha256': evaluate.digest(path)})
                    self.assertEqual(binding[field]['sha256'], report['evidence_sha256'][path])
            self.assertEqual(report['method']['sources'], self.identity['sources'])

    def test_same_seed_cli_inversion_changes_role_binding_despite_same_union(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            normal, reversed_report = self.report(root), self.report(root, reverse=True)
            self.assertEqual(normal['evidence_sha256'], reversed_report['evidence_sha256'])
            self.assertEqual(normal['sample_scope']['path_seeds'], reversed_report['sample_scope']['path_seeds'])
            self.assertNotEqual(normal['arm_bindings'], reversed_report['arm_bindings'])
            self.assertEqual(normal['arm_bindings']['baseline'], reversed_report['arm_bindings']['candidate'])
            self.assertNotEqual(normal['statistics'], reversed_report['statistics'])

    def test_final_gate_rejects_role_inversion_and_binding_corruption(self):
        builder = module('binding_builder', ROOT / 'reports/build_final.py')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = self.report(root)
            # Cohort size is independently checked in production; this tiny fixture
            # exercises provenance without constructing the full measured cohort.
            report['sample_scope'].update(stock_days=4, path_count_per_stock=16)
            pairs = [dict(baseline=str(root / 'baseline'), candidate=str(root / 'candidate'), seed_offset=0),
                     dict(baseline=str(root / 'noise'), candidate=str(root / 'unused'), seed_offset=10000)]
            loaded = {str(root / name): dict(summary=dict(arms=[dict(inputs='inputs.json', result='repeat-1/result.json')]),
                      inputs=dict(plan=dict(path_seeds=report['sample_scope']['path_seeds'][role])))
                      for name, role in [('baseline', 'baseline'), ('candidate', 'candidate'),
                                         ('noise', 'reference_noise'), ('unused', 'reference_noise')]}
            with patch.object(builder, 'checked_hashes') as checks, patch.object(builder, 'digest', return_value=report['evaluator_sha256']):
                self.assertEqual(builder.check_ic_binding(report, pairs, loaded)['baseline'], str(root / 'baseline'))
                self.assertEqual(checks.call_args_list[1].args[0], report['method']['sources'])
                mutations = {}
                swapped = copy.deepcopy(report)
                bindings = swapped['arm_bindings']
                bindings['baseline'], bindings['candidate'] = bindings['candidate'], bindings['baseline']
                mutations['same-seed role swap'] = swapped
                for field, value in [('repeat', 2), ('directory', '/incorrect')]:
                    bad = copy.deepcopy(report)
                    bad['arm_bindings']['candidate'][field] = value
                    mutations[field] = bad
                for field, value in [('path', str(root / 'baseline/repeat-1/result.json')), ('sha256', 'bad')]:
                    bad = copy.deepcopy(report)
                    bad['arm_bindings']['candidate']['result'][field] = value
                    mutations['result ' + field] = bad
                bad = copy.deepcopy(report)
                del bad['arm_bindings']
                mutations['missing schema'] = bad
                for name, bad in mutations.items():
                    with self.subTest(defect=name), self.assertRaises(ValueError):
                        builder.check_ic_binding(bad, pairs, loaded)

    def test_statistical_and_normalization_functions_are_unchanged(self):
        def functions(path):
            return {node.name: ast.dump(node, include_attributes=False)
                    for node in ast.parse(path.read_text()).body if isinstance(node, ast.FunctionDef)}
        before = functions(ROOT / 'scripts/evaluate_results.py')
        after = functions(Path(__file__).with_name('evaluate_results.py'))
        for name in before.keys() - {'main', 'load_arm'}:
            self.assertEqual(before[name], after[name], name)


if __name__ == '__main__':
    unittest.main()
