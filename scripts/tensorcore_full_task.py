"""One complete interleaved corrected-baseline/candidate pair, under guardian."""
import gc
import json
import sys
from contextlib import nullcontext


def run(output, backend):
    from launch_diagnosis import ROOT, ACCEPTED
    sys.path[:0]=[str(ROOT/'src'),str(ACCEPTED.parent/'src')]
    import torch
    import native16
    import timing_multi
    from tensorcore_linear import batch_projections
    from payload_diagnosis import write_json
    summary=dict(status='in_progress',backend=backend,
        baseline='frozen kernels with repaired sampling instrumentation',arms=[])
    original_argv=sys.argv
    try:
        for arm in ('baseline','candidate'):
            directory=output/arm
            sys.argv=['timing_multi','--policy','sequential','--output',str(directory),'--repeats','1']
            with (batch_projections(native16,torch,backend) if arm=='candidate' else nullcontext()):
                timing_multi.main()
            result=json.loads((directory/'repeat-1/result.json').read_text())
            if not result['complete'] or result['path_count']!=64 or not result['all_horizons_covered']:
                raise RuntimeError('full-horizon coverage failed')
            summary['arms'].append(dict(arm=arm,result=str(directory.relative_to(output) / 'repeat-1/result.json'),
                seconds=result['seconds'],events=result['events'],events_per_second=result['events']/result['seconds'],
                coverage=True,allocator=result['allocator']))
            write_json(output/'full-progress.json',summary)
            gc.collect();torch.cuda.empty_cache()
        summary['status']='paired_full_horizon_complete'
        summary['limitation']='One pair only; repeated final performance and IC/noise validation still required.'
        write_json(output/'full-results.json',summary)
    finally:
        sys.argv=original_argv
