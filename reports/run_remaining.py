"""Run the remaining four guarded experiments sequentially; stop on failure."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path('/hanv/hyh/projects/otter_parallel_20261113/speed/OTTER/.venv-bench/bin/python')
RUNS = [
    ('masked-native64-s100', 'launch_masked.py', 'pool', 100),
    ('direct-baseline-s100', 'launch_direct.py', 'baseline', 100),
    ('direct-baseline-s200', 'launch_direct.py', 'baseline', 200),
    ('masked-native64-s200', 'launch_masked.py', 'pool', 200),
]

def main():
    progress = ROOT/'reports/repeated-progress.json'
    rows = []
    for key, launcher, arm, seed in RUNS:
        argv = [str(PYTHON), '-B', str(ROOT/'scripts'/launcher), '--key', key,
                '--mode', 'full', '--arm', arm, '--seed-offset', str(seed), '--enable-gpu']
        if arm == 'pool':
            argv += ['--size','64','--backend','native']
        row = dict(key=key, arm=arm, seed_offset=seed, started=time.time(), status='running')
        rows.append(row)
        progress.write_text(json.dumps(rows,indent=2)+'\n')
        print(json.dumps(row),flush=True)
        rc = subprocess.call(argv,cwd=ROOT,env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'))
        row.update(returncode=rc,finished=time.time(),status='complete' if rc==0 else 'failed')
        progress.write_text(json.dumps(rows,indent=2)+'\n')
        if rc:
            return rc
        result = json.loads((ROOT/'raw'/key/'full-results.json').read_text())
        if result['status'] != 'single_arm_full_horizon_complete':
            raise RuntimeError('incomplete guarded result: '+key)
        print(json.dumps(dict(key=key,seconds=result['arms'][0]['seconds'],
                              events=result['arms'][0]['events'])),flush=True)
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
