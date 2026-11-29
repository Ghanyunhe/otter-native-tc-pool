#!/usr/bin/env python3
"""Explicit guardian-backed full-model batch capacity screen."""
import argparse
import json
from pathlib import Path
from launch_diagnosis import prepare, accepted, ROOT, file_digest, persist_manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--key', required=True)
    parser.add_argument('--enable-gpu', action='store_true')
    args = parser.parse_args()
    output, argv, env = prepare(args.key, 'short', args.enable_gpu)
    inputs = json.loads(Path(env['OTTER_DIAGNOSIS_INPUTS_FILE']).read_text())
    for path in sorted((ROOT / 'raw/diagnosis-final-v1').glob('reference-tokens-*.json')):
        inputs[str(path)] = file_digest(path)
    env['OTTER_DIAGNOSIS_INPUTS_FILE'] = str(persist_manifest(inputs))
    env['OTTER_TC_BACKEND'] = 'triton'
    argv[1] = str(Path(__file__).with_name('payload_pool.py'))
    return accepted.guard(output, argv, env, timeout=1770, require_observer=True, idle_check=accepted.idle)


if __name__ == '__main__':
    raise SystemExit(main())
