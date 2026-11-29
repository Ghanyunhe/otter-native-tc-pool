"""Guarded direct large-batch experiments; preserves the delivered baseline."""
import argparse
import json
import os
from pathlib import Path
import re
import sys

STAGE = Path(__file__).resolve().parents[1]
ROOT = STAGE.parent
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT/'scripts')]
from launch_diagnosis import prepare, accepted, file_digest, persist_manifest
from bind_artifacts import bind_artifacts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--key',required=True)
    p.add_argument('--mode',choices=('primitives','replay','correctness','full'),required=True)
    p.add_argument('--profile',default='wide')
    p.add_argument('--seed-offset',type=int,default=0)
    p.add_argument('--enable-gpu',action='store_true')
    a=p.parse_args()
    if not re.fullmatch('[a-z][a-z0-9-]{0,63}',a.key): p.error('invalid unique run key')
    if not 0 <= a.seed_offset <= 1_000_000_000: p.error('invalid seed offset')
    from profiles import PROFILES
    if a.profile not in PROFILES and not (a.profile=='sweep' and a.mode=='replay'): p.error('unknown candidate profile')
    # Reuse established manifest, protocol and enable checks; only the new
    # experiment output lives beneath this isolated continuation directory.
    _,argv,env=prepare('large-'+a.key,'short',a.enable_gpu)
    output=STAGE/'raw'/a.key
    if output != output.resolve() or output.exists(): raise ValueError('new non-aliased output required')
    env.update(FORMAL_OBSERVER_OUTPUT=str(output), OTTER_LARGE_MODE=a.mode,
               OTTER_LARGE_PROFILE=a.profile, OTTER_POOL_BACKEND='native',
               OTTER_POOL_ARM='pool',OTTER_POOL_SIZE='64',OTTER_POOL_SEED_OFFSET=str(a.seed_offset))
    bind_artifacts(env)
    sources=json.loads(Path(env['OTTER_DIAGNOSIS_MANIFEST_FILE']).read_text())
    for folder in (STAGE/'src',STAGE/'scripts'):
        for path in folder.rglob('*.py'): sources[str(path)]=file_digest(path)
    inputs=json.loads(Path(env['OTTER_DIAGNOSIS_INPUTS_FILE']).read_text())
    for folder in (STAGE/'build',ROOT/'raw/.masked-build'):
        for path in folder.rglob('*'):
            if path.is_file() and path.suffix in ('.json','.so','.cu','.cubin','.ptx'):
                sources[str(path)]=file_digest(path); inputs[str(path)]=file_digest(path)
    masked_build=json.loads((ROOT/'raw/.masked-build/build.json').read_text())
    for field in ('frozen_source','frozen_build_source'):
        path=Path(masked_build[field])
        sources[str(path)]=file_digest(path)
    for path in [ROOT/'reports/numerical-contract.json',*sorted((ROOT/'raw/diagnosis-final-v1').glob('reference-tokens-*.json'))]:
        inputs[str(path)]=file_digest(path)
    env['OTTER_DIAGNOSIS_MANIFEST_FILE']=str(persist_manifest(sources))
    env['OTTER_DIAGNOSIS_INPUTS_FILE']=str(persist_manifest(inputs))
    argv=[argv[0],str(STAGE/'scripts/payload_large.py'),'collect',a.key,'short' if a.mode!='full' else 'full']
    return accepted.guard(output,argv,env,timeout=1770,require_observer=True,idle_check=accepted.idle)

if __name__=='__main__': raise SystemExit(main())
