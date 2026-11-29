#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
PY=/hanv/hyh/projects/otter_parallel_20261113/speed/OTTER/.venv-bench/bin/python
case "${1:---cpu}" in
  --cpu)
    "$PY" scripts/verify_delivery.py --all
    "$PY" -B -m unittest discover -s tests -q
    ;;
  --gpu)
    [ "$#" -eq 2 ] || { echo 'usage: repro.sh --gpu UNIQUE_KEY' >&2; exit 2; }
    exec "$PY" scripts/launch_diagnosis.py --key "$2" --mode short --enable-gpu
    ;;
  --pool-screen)
    [ "$#" -eq 2 ] || { echo 'usage: repro.sh --pool-screen UNIQUE_KEY' >&2; exit 2; }
    exec "$PY" -B scripts/launch_masked.py --key "$2" --mode short --backend native --enable-gpu
    ;;
  --pool-full)
    [ "$#" -eq 3 ] || { echo 'usage: repro.sh --pool-full UNIQUE_KEY SEED_OFFSET' >&2; exit 2; }
    exec "$PY" -B scripts/launch_masked.py --key "$2" --mode full --arm pool --size 64 --backend native --seed-offset "$3" --enable-gpu
    ;;
  --baseline-full|--instrumented-full)
    [ "$#" -eq 3 ] || { echo 'usage: repro.sh --baseline-full|--instrumented-full UNIQUE_KEY SEED_OFFSET' >&2; exit 2; }
    arm=baseline
    [ "$1" != --instrumented-full ] || arm=instrumented
    exec "$PY" -B scripts/launch_direct.py --key "$2" --mode full --arm "$arm" --seed-offset "$3" --enable-gpu
    ;;
  *) echo 'usage: repro.sh [--cpu | --gpu KEY | --pool-screen KEY | --pool-full KEY SEED_OFFSET | --baseline-full KEY SEED_OFFSET | --instrumented-full KEY SEED_OFFSET]' >&2; exit 2 ;;
esac
