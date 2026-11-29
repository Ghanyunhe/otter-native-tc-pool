"""Evaluate three completed seed pairs with the frozen original CPU statistics.

Run after GPU timing: each of the six trajectory sets is loaded once, then its
normalized in-memory result is reused for the cyclic independent-noise control.
Existing reports are never overwritten. Guardian/correctness checks are separate.
"""
import json
from pathlib import Path
import sys

STAGE = Path(__file__).resolve().parents[1]
ROOT = STAGE.parent
OFFSETS = (0, 100, 200)
ROLES = ('baseline', 'candidate', 'reference_noise')
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT/'scripts'))
import evaluate_results as evaluator


def evaluate(stage=STAGE, engine=evaluator):
    stage = Path(stage).resolve()
    outputs = {seed: stage/'reports'/f'ic-pair-s{seed}.json' for seed in OFFSETS}
    engine.require(all(not path.exists() for path in outputs.values()),
                   'pair report already exists; preserve previous evidence')
    helper_hash = engine.digest(__file__)
    evaluator_hash = engine.digest(engine.__file__)
    original, identity = engine.load_original()
    manifest = engine.read_json(engine.MANIFEST)
    cache = {}
    for seed in OFFSETS:
        for arm in ('baseline', 'ffn'):
            directory = stage/'raw'/f'full-{arm}-s{seed}'/'pool'
            loaded = engine.load_arm(directory, engine.MANIFEST, original, 1)
            engine.require(loaded['inputs']['plan']['path_seeds'] ==
                           [value+seed for value in range(20261022, 20261038)],
                           'seed offset does not match run identity')
            engine.require(loaded['counters']['invalid_tokens'] == 0,
                           'invalid token in completed arm')
            cache[seed, arm] = loaded
    reports = {}
    for index, seed in enumerate(OFFSETS):
        noise_seed = OFFSETS[(index+1) % len(OFFSETS)]
        arms = [cache[seed, 'baseline'], cache[seed, 'ffn'], cache[noise_seed, 'baseline']]
        report = engine.compare_arms(*arms, manifest, original)
        engine.require(report['status'] == 'complete_smoke_evaluation'
                       and set(report['counters']) == set(ROLES)
                       and all(row['invalid_tokens'] == 0 for row in report['counters'].values()),
                       'pair evaluation incomplete or has invalid tokens')
        report['method'] = identity
        report['arm_binding_version'] = 1
        report['arm_bindings'] = {role: arm['binding'] for role, arm in zip(ROLES, arms)}
        report['evidence_sha256'] = {path: sha for arm in arms
                                   for path, sha in arm['evidence_sha256'].items()}
        report['evaluator_sha256'] = evaluator_hash
        report['pair_helper_sha256'] = helper_hash
        report['pair_seed_offset'] = seed
        report['noise_seed_offset'] = noise_seed
        reports[seed] = report
    engine.require(engine.digest(__file__) == helper_hash
                   and engine.digest(engine.__file__) == evaluator_hash,
                   'evaluation code changed during execution')
    # Validate serialization before creating any report; exclusive creation also
    # protects against another process writing an output after the initial check.
    encoded = {seed: json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+'\n'
               for seed, report in reports.items()}
    for seed, output in outputs.items():
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open('x') as stream:
            stream.write(encoded[seed])
    return dict(status='complete_smoke_evaluation', unique_arms_loaded=len(cache),
                outputs={str(seed): str(path) for seed, path in outputs.items()},
                limitations='Prepared cohort descriptive comparison; not statistical equivalence.')


if __name__ == '__main__':
    print(json.dumps(evaluate(), indent=2, allow_nan=False))
