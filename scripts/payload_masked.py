"""Guarded collector and GPU worker; importing this file never initializes CUDA."""
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import time

sys.dont_write_bytecode = True
from launch_diagnosis import ROOT, PYTHON, UUID, BASELINE, accepted, file_digest, OBSERVER


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)


def read_manifest(name):
    path = Path(os.environ[name])
    data = path.read_bytes()
    if path.is_symlink() or path.stem != hashlib.sha256(data).hexdigest():
        raise ValueError('launch manifest identity mismatch')
    result = json.loads(data)
    if not result or any(file_digest(p) != sha for p, sha in result.items()):
        raise ValueError('launch file changed')
    return result


def validate(key, mode):
    if not re.fullmatch(r'[a-z][a-z0-9-]{0,63}', key) or mode not in ('short','full'):
        raise ValueError('fixed candidate measurement configuration required')
    if os.environ.get('OTTER_POOL_BACKEND') not in ('native','triton'):
        raise ValueError('fixed BF16 candidate backend required')
    output = ROOT / 'raw' / key
    if output != output.resolve():
        raise ValueError('output aliases forbidden')
    accepted.require_guard(output)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != UUID:
        raise ValueError('assigned GPU UUID isolation required')
    return output, read_manifest('OTTER_DIAGNOSIS_MANIFEST_FILE'), read_manifest('OTTER_DIAGNOSIS_INPUTS_FILE')


def collect(key, mode):
    output, sources, inputs = validate(key, mode)
    from resource_retry import ResourceSamples, query_platform
    for name, value in [('source-manifest', sources), ('input-manifest', inputs)]:
        write_json(output / (name + '.json'), value)
    for source in sources:
        dest = output / 'source-snapshot' / Path(source).relative_to('/')
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
    identity = accepted.proc_identity(os.getpid())
    observer = subprocess.Popen([str(PYTHON), str(BASELINE / 'src/formal_observer.py'),
        str(OBSERVER), 'observe', str(output), str(os.getpid()), str(identity['starttime'])])
    collector = ResourceSamples(output, platform_query=query_platform, interval=1)
    worker = None
    rc = 1
    try:
        nonce = secrets.token_hex(16)
        argv = [str(PYTHON), str(Path(__file__).resolve()), 'worker', key, mode, nonce]
        worker = subprocess.Popen(argv, stdin=subprocess.DEVNULL)
        collector.event('worker_started', pid=worker.pid, nonce=nonce, argv=argv)
        deadline = time.monotonic() + 10
        while True:
            try:
                collector.attach(worker.pid, nonce=nonce, pod=accepted.POD, uuid=UUID)
                if collector.bindings[worker.pid].identity['argv'] != argv + ['']:
                    raise ValueError('worker exec identity not ready')
                break
            except ValueError:
                if worker.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError('worker identity unavailable')
                time.sleep(0.01)
        rc = worker.wait()
    finally:
        if worker is not None:
            if worker.poll() is None:
                worker.terminate()
                try:
                    worker.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    worker.kill(); worker.wait()
            collector.mark_terminal(worker.pid, worker.returncode)
            collector.sample_once()
            if worker.pid in collector.bindings:
                collector.observe_residual_until(worker.pid, timeout=2)
        summary = collector.close(outcome='worker_waited' if rc == 0 else 'worker_error')
        write_json(output / 'resource-summary.json', summary)
        source_after = {p: file_digest(p) for p in sources}
        input_after = {p: file_digest(p) for p in inputs}
        write_json(output / 'source-manifest-after.json', source_after)
        write_json(output / 'input-manifest-after.json', input_after)
        write_json(output / 'collect-terminal.json', dict(returncode=rc,
            source_unchanged=source_after == sources, inputs_unchanged=input_after == inputs))
        try:
            observer_rc = observer.wait(timeout=10)
        except subprocess.TimeoutExpired:
            observer.terminate(); observer.wait(timeout=2)
            observer_rc = 1
    if rc or observer_rc or summary['errors'] or not summary['attribution_proven']:
        raise RuntimeError('worker, observer or resource attribution failed')
    return 0


def worker(key, mode, nonce):
    if not re.fullmatch('[0-9a-f]{32}', nonce):
        raise ValueError('fresh worker nonce required')
    output, _, _ = validate(key, mode)
    from preflight_worker import cuda_device_uuid
    actual = cuda_device_uuid()
    if actual.lower() != UUID.lower():
        raise ValueError('actual CUDA UUID mismatch')
    write_json(output / 'cuda-device.json', {'cuda_uuid': actual})
    if mode == 'full':
        sys.path[:0] = [str(ROOT/'src'), str(ROOT.parent/'native_batch_continuous_20261128/src')]
        import fixed_pool
        from masked_pool import MaskedScheduler, load_qkv
        original = fixed_pool.PoolScheduler
        try:
            fixed_pool.PoolScheduler = MaskedScheduler
            from pool_full_task import run
            run(output)
            summary = json.loads((output/'full-results.json').read_text())
            summary['scheduler_variant'] = 'masked_fixed_slots'
            summary['masked_qkv_build'] = load_qkv()[2]
            write_json(output/'full-results.json', summary)
        finally:
            fixed_pool.PoolScheduler = original
    else:
        from masked_pool_probe import run
        run(output)
    return 0


if __name__ == '__main__':
    if len(sys.argv) == 4 and sys.argv[1] == 'collect':
        raise SystemExit(collect(*sys.argv[2:]))
    if len(sys.argv) == 5 and sys.argv[1] == 'worker':
        raise SystemExit(worker(*sys.argv[2:]))
    raise SystemExit('collect KEY short | worker KEY short NONCE required')
