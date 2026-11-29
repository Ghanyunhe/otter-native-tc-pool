"""Direct experiments retain the original canonical GPU guardian and observer."""
import argparse
import json
from pathlib import Path
from launch_diagnosis import prepare, accepted, ROOT, persist_manifest, file_digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--key', required=True)
    p.add_argument('--mode', choices=('short', 'full'), required=True)
    p.add_argument('--arm', choices=('pool', 'baseline', 'instrumented'), default='pool')
    p.add_argument('--size', type=int, choices=(32, 64), default=32)
    p.add_argument('--backend', choices=('native', 'triton'), default='triton')
    p.add_argument('--seed-offset', type=int, default=0)
    p.add_argument('--enable-gpu', action='store_true')
    args = p.parse_args()
    if not 0 <= args.seed_offset <= 1_000_000_000:
        p.error('seed offset out of range')
    output, argv, env = prepare(args.key, 'short', args.enable_gpu)
    env.update(OTTER_POOL_BACKEND=args.backend, OTTER_POOL_ARM=args.arm,
               OTTER_POOL_SIZE=str(args.size), OTTER_POOL_SEED_OFFSET=str(args.seed_offset))
    inputs = json.loads(Path(env['OTTER_DIAGNOSIS_INPUTS_FILE']).read_text())
    for path in [ROOT/'reports/numerical-contract.json', *sorted((ROOT/'raw/diagnosis-final-v1').glob('reference-tokens-*.json'))]:
        inputs[str(path)] = file_digest(path)
    env['OTTER_DIAGNOSIS_INPUTS_FILE'] = str(persist_manifest(inputs))
    from bind_artifacts import bind_artifacts
    bind_artifacts(env)
    argv[1], argv[-1] = str(Path(__file__).with_name('payload_direct.py')), args.mode
    return accepted.guard(output, argv, env, timeout=1770, require_observer=True, idle_check=accepted.idle)


if __name__ == '__main__':
    raise SystemExit(main())
