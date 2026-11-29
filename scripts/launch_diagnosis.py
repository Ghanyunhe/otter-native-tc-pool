#!/usr/bin/env python3
"""Isolated diagnosis entry using the original canonical guardian."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT.parent / 'native_batch_20261127'
ACCEPTED = ROOT.parent / 'native_batch_continuous_20261128' / 'launch_optimization.py'
PYTHON = Path('/hanv/hyh/projects/otter_parallel_20261113/speed/OTTER/.venv-bench/bin/python')
PAYLOAD = ROOT / 'scripts' / 'payload_diagnosis.py'
UUID = 'GPU-7e4c9b30-5fdb-9c12-1991-05e351f1218a'
MODES = ('short', 'full')
PROTOCOL = ROOT / 'scripts/probe_protocol.json'
OBSERVER = ROOT / 'scripts/observe_diagnosis.py'
MODEL_ROOT = ROOT.parent / 'ic_eval_20261126/fast_A_source'
DATA = ROOT.parent / 'ic_eval_20261126/prepared_smoke/data'
WEIGHTS = ROOT.parent / 'inputs/step-000167777-24ab4e6e8eb0.pt'

spec = importlib.util.spec_from_file_location('accepted_guard', ACCEPTED)
accepted = importlib.util.module_from_spec(spec)
spec.loader.exec_module(accepted)
assert Path(sys.modules['timing_budget'].__file__).resolve() == BASELINE / 'src/timing_budget.py'
assert Path(sys.modules['timing_guard'].__file__).resolve() == BASELINE / 'src/timing_guard.py'
assert accepted.UUID == UUID


def output_for(key):
    if not re.fullmatch(r'[a-z][a-z0-9-]{0,63}', key):
        raise ValueError('invalid run key')
    output = ROOT / 'raw' / key
    if output != output.resolve():
        raise ValueError('output aliases forbidden')
    if output.exists():
        raise FileExistsError('run key already exists')
    return output


def source_manifest():
    paths = [ACCEPTED, PROTOCOL, MODEL_ROOT / 'fast_config.json']
    for folder in (ROOT / 'scripts', ROOT / 'src', ACCEPTED.parent / 'src',
                   BASELINE / 'src', MODEL_ROOT / 'model', MODEL_ROOT / 'tools'):
        paths.extend(p for p in folder.rglob('*.py') if p.is_file())
    for folder in (ACCEPTED.parent / 'build', MODEL_ROOT / 'model'):
        paths.extend(p for p in folder.rglob('*') if p.is_file() and p.suffix in ('.so', '.cu', '.cuh'))
    return {str(p): file_digest(p) for p in sorted(set(paths))}


def file_digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def input_manifest():
    paths = [WEIGHTS, MODEL_ROOT.parent / 'fast-case0/infer/inputs.json']
    paths.extend(p for p in DATA.rglob('*') if p.is_file())
    return {str(p): file_digest(p) for p in sorted(set(paths))}


def persist_manifest(value):
    data = json.dumps(value, sort_keys=True).encode()
    directory = ROOT / 'raw/.launch-manifests'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (hashlib.sha256(data).hexdigest() + '.json')
    try:
        with path.open('xb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
    except FileExistsError:
        if path.is_symlink() or path.read_bytes() != data:
            raise ValueError('manifest identity conflict')
    return path


def prepare(key, mode, enabled):
    if not enabled:
        raise RuntimeError('GPU disabled: explicit --enable-gpu required')
    if mode not in MODES:
        raise ValueError('invalid diagnosis mode')
    if mode == 'full':
        raise ValueError('full-horizon mode is not implemented; use short diagnosis only')
    output = output_for(key)
    if not PAYLOAD.is_file():
        raise FileNotFoundError(f'diagnosis payload not implemented: {PAYLOAD}')
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise ValueError('fixed bench Python required')
    if not tracking_ready():
        raise RuntimeError('local diagnosis protocol/observer incomplete')
    manifest = source_manifest()
    inputs = input_manifest()
    argv = [str(PYTHON), str(PAYLOAD), 'collect', key, mode]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=UUID, PYTHONDONTWRITEBYTECODE='1',
               FORMAL_OBSERVER_OUTPUT=str(output), FORMAL_TRACKING_PYTHON=str(PYTHON),
               OTTER_DIAGNOSIS_MANIFEST_FILE=str(persist_manifest(manifest)),
               OTTER_DIAGNOSIS_INPUTS_FILE=str(persist_manifest(inputs)),
               TRITON_CACHE_DIR=str(ROOT / 'raw/.triton-cache'),
               TORCH_EXTENSIONS_DIR=str(ROOT / 'raw/.torch-extensions'))
    for name in ('GIT_DIR', 'GIT_WORK_TREE', 'OTTER_SOURCE_MANIFEST', 'OTTER_SWANLAB_METRICS'):
        env.pop(name, None)
    return output, argv, env


def tracking_ready():
    if not PROTOCOL.is_file() or not OBSERVER.is_file():
        return False
    from probe_contract import validate_protocol
    validate_protocol(json.loads(PROTOCOL.read_text()))
    return True


def launch(key, mode, enabled):
    output, argv, env = prepare(key, mode, enabled)
    # The local observer is actually executed through the original proxy.
    # Its receipt cannot be replaced by a collector-written success flag.
    if not tracking_ready():
        raise RuntimeError('diagnosis tracking protocol and observer integration not implemented')
    return accepted.guard(output, argv, env, timeout=1770, require_observer=True, idle_check=accepted.idle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--key', required=True)
    parser.add_argument('--mode', choices=MODES, required=True)
    parser.add_argument('--enable-gpu', action='store_true')
    args = parser.parse_args()
    return launch(args.key, args.mode, args.enable_gpu)


if __name__ == '__main__':
    raise SystemExit(main())
