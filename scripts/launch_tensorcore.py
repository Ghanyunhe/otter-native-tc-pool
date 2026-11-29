#!/usr/bin/env python3
"""Explicit guarded entry for short candidate screening."""
import argparse
import json
from launch_diagnosis import PYTHON, accepted, prepare, ROOT, persist_manifest, file_digest
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--key', required=True)
    parser.add_argument('--enable-gpu', action='store_true')
    parser.add_argument('--backend', choices=('torch','triton'), default='torch')
    parser.add_argument('--mode', choices=('short','full'), default='short')
    args = parser.parse_args()
    output, argv, env = prepare(args.key, 'short', args.enable_gpu)
    env['OTTER_TC_BACKEND'] = args.backend
    inputs = json.loads(Path(env['OTTER_DIAGNOSIS_INPUTS_FILE']).read_text())
    for p in [ROOT/'reports/numerical-contract.json', *sorted((ROOT/'raw/diagnosis-final-v1').glob('reference-tokens-*.json'))]:
        inputs[str(p)] = file_digest(p)
    env['OTTER_DIAGNOSIS_INPUTS_FILE'] = str(persist_manifest(inputs))
    argv[1] = str(Path(__file__).with_name('payload_tensorcore.py'))
    argv[-1] = args.mode
    return accepted.guard(output, argv, env, timeout=1770, require_observer=True, idle_check=accepted.idle)


if __name__ == '__main__':
    raise SystemExit(main())
