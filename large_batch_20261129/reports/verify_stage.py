"""Read-only validation of large-batch primitives, fixed-work replay and full runs.

No GPU work occurs here. Full provenance verification hashes model inputs and
should run after timed GPU experiments. Pure *_data helpers support small CPU
fixtures without filesystem scans. Passing this verifier does not establish a
repeated end-to-end speedup or IC equivalence by itself.
"""
import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

STAGE = Path(__file__).resolve().parents[1]
ROOT = STAGE.parent
sys.dont_write_bytecode = True
sys.path[:0] = [str(STAGE/'scripts'), str(ROOT/'scripts'), str(ROOT/'reports')]
from profiles import PROFILES

HEADS = {'m16n256': (16,256,4), 'm32n256': (32,256,4), 'm64n128': (64,128,8)}
PROJECTS = {'m16n64': (16,64), 'm16n128': (16,128), 'm32n64': (32,64), 'm32n128': (32,128)}
CASES = [(32,[4096]*32,False),(64,[128,4096]*32,False),(64,[128,4096]*32,True)]


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def limits():
    return read(ROOT/'reports/numerical-contract.json')['logits']


def numeric(row, gate):
    return (row.get('finite') is True
        and all(type(row.get(k)) in (int,float) and math.isfinite(row[k]) for k in ('max_abs','nrmse','cosine'))
        and 0 <= row['max_abs'] <= gate['max_abs'] and 0 <= row['nrmse'] <= gate['nrmse']
        and gate['min_cosine'] <= row['cosine'] <= 1.000001)


def close(a,b):
    return (type(a) in (int,float) and math.isfinite(a)
            and math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12))


def timing(data, repeats, steps=128):
    rows=data['rows']
    expected=[(r,a) for r in range(repeats) for a in ((1,0) if r%2 else (0,1))]
    require([(r['repeat'],r['arm']) for r in rows] == expected, 'timing arms/repeats/order differ')
    require(all(type(r['steps']) is int and r['steps']==steps
        and all(type(r.get(k)) in (int,float) and math.isfinite(r[k]) and r[k]>0
                for k in ('gpu_interval_ms_per_step','wall_ms_per_step')) for r in rows),
        'incomplete/nonfinite fixed-work timing')
    medians=[statistics.median(r['gpu_interval_ms_per_step'] for r in rows if r['arm']==a) for a in (0,1)]
    require(len(data['median_gpu_interval_ms'])==2 and
            all(close(a,b) for a,b in zip(data['median_gpu_interval_ms'],medians)), 'timing median mismatch')
    require(bool(data.get('scope')), 'timing scope missing')
    return dict(baseline_ms=medians[0],candidate_ms=medians[1],latency_ratio=medians[1]/medians[0])


def mask_bits(step):
    cycle=(0x5555,0xAAAA,0x8001,0x0F0F,0xF0F0,0x7FFF,0xFFFE,0x8421)
    base=cycle[step%len(cycle)];shift=(step//len(cycle))%16
    return ((base<<shift)|(base>>(16-shift)))&0xFFFF


def active_mask(step,batch,sparse):
    return [int(bool(mask_bits(step)&(1<<(i%16)))) for i in range(batch)] if sparse else [1]*batch


def dispatch(row, kernel, batch, variant=None):
    require(row.get('kernel')==kernel and type(row.get('batch')) is int and row['batch']==batch,
            'wrong kernel/batch dispatch identity')
    if kernel.startswith('attention64_'):
        grid=[1,13,batch] if kernel.endswith('forward') else [8,1,batch]
        require(row.get('grid')==grid and row.get('parameter_bytes')==29696, 'attention is not a full row-grid launch')
    elif kernel=='large_head':
        m,n,w=HEADS[variant]
        require(row.get('variant')==variant and row.get('grid')==[49152//n,math.ceil(batch/m)]
                and (row.get('tile_m'),row.get('tile_n'),row.get('num_warps'),row.get('num_stages'))==(m,n,w,3),
                'head launch tile/grid identity mismatch')
    else:
        m,n=PROJECTS[variant]
        width=2048 if kernel=='large_tc_ffn' else 768
        require(row.get('variant')==variant and row.get('grid')==[math.ceil(batch/m),math.ceil(width/n)],
                'Tensor Core projection launch tile/grid identity mismatch')


def expected_dispatches(profile,batch,layers=16):
    spec=PROFILES[profile]; result=[]
    for _ in range(3):  # two warmup submissions and one CUDA Graph capture
        for _ in range(layers):
            if spec['attention']:
                result += [('attention64_forward',batch,None),('attention64_combine',batch,None)]
            if batch>=32:
                result += [('large_tc_'+op,batch,spec['projection']) for op in ('out','ffn','w2') if op in spec['operations']]
        if spec['head'] and batch>16:
            variant=('m32n256' if batch<=32 else 'm64n128') if spec['head']=='adaptive' else spec['head']
            result.append(('large_head',batch,variant))
    return result


def replay_data(data, profile, gate):
    require(profile in PROFILES and profile!='baseline', 'explicit candidate profile required')
    require(data['status']=='fixed_work_screen_complete' and data['limits']==gate, 'incomplete replay or altered gate')
    names=data['profiles']
    require(len(names)==len(set(names)) and profile in names and all(n in PROFILES for n in names), 'invalid replay profiles')
    expected=[(name,batch,contexts,sparse) for batch,contexts,sparse in CASES for name in names]
    actual=[(r['profile'],r['batch'],r['contexts'],r['sparse']) for r in data['records']]
    require(actual==expected, 'missing/duplicate/reordered replay cases')
    layers=data['model']['config']['n_layers']
    require(layers==16, 'model layer count changed')
    accepted={name:True for name in names}; selected=[]; dispatches=[]
    for record in data['records']:
        name,batch,sparse=record['profile'],record['batch'],record['sparse']
        rows=record['rows']; steps=record['steps']
        require(type(steps) is int and 1<=steps<=256 and len(rows)==steps
                and [r['step'] for r in rows]==list(range(steps)), 'replay step inventory invalid')
        row_ok=True
        for row in rows:
            require(row['active_rows']==sum(active_mask(row['step'],batch,sparse)), 'fixed replay mask schedule changed')
            row_ok &= numeric(row,gate) and all(row.get(k) is True for k in
                ('inactive_unchanged','scratch_finite','positions_equal'))
        caches=record['caches']
        cache_ok=(len(caches)==batch and {c['row'] for c in caches}==set(range(batch)))
        if cache_ok:
            for cache in caches:
                count=sum(active_mask(s,batch,sparse)[cache['row']] for s in range(256))
                cache_ok &= (cache['active_steps']==count and type(cache['worst_nrmse']) in (int,float)
                    and math.isfinite(cache['worst_nrmse']) and 0<=cache['worst_nrmse']<=gate['nrmse'])
        passed=steps==256 and row_ok and cache_ok
        require(type(record['accepted']) is bool and record['accepted']==passed, 'replay acceptance disagrees with raw checks')
        accepted[name] &= passed
        graphs=record['graphs']
        require(len(graphs)==2 and all(g['batch']==batch and g['capture_preserved'] is True
            and g['capture_restore_bytes']>0 and type(g['replays']) is int and g['replays']>=steps
            and len(g['qkv_binary_sha256'])==64 for g in graphs), 'capture/cache preservation evidence invalid')
        dispatches.extend(expected_dispatches(name,batch,layers))
        if passed:
            measure=timing(record['timing'],3)
            require(close(record['latency_ratio'],measure['latency_ratio']), 'replay latency ratio mismatch')
            logical=sum(sum(active_mask(s,batch,sparse)) for s in range(128))
            require(record['logical_steps_per_trial']==logical, 'fixed replay logical work changed')
            if name==profile:
                selected.append(dict(batch=batch,sparse=sparse,steps=steps,logical_steps_per_trial=logical,**measure))
        else:
            require('timing' not in record and 'latency_ratio' not in record, 'failed case reports accepted timing')
    require(data['profile_acceptance']==accepted, 'profile acceptance summary mismatch')
    require(len(data['dispatches'])==len(dispatches), 'capture dispatch inventory incomplete')
    for row,wanted in zip(data['dispatches'],dispatches,strict=True):dispatch(row,*wanted)
    require(accepted[profile] and len(selected)==3, 'selected profile failed numerical/isolation coverage')
    return dict(profile=profile,teacher_steps=768,cases=selected,profile_acceptance=accepted,
                dispatch_attribution='Deterministic case/profile capture order; each graph has two warmups and one capture.',
                scope='Fixed-token model replay only; no full-task speedup claim')


def primitives_data(data,gate):
    require(data['status']=='screen_complete', 'incomplete primitive screen')
    wanted={(b,'head',v,None) for b in (16,32,64) for v in HEADS}
    wanted|={(b,op,v,None) for b in (16,32,64) for op in ('out','w2','ffn') for v in PROJECTS}
    wanted|={(b,'attention','native64',lengths) for b in (16,32,64) for lengths in ('long','mixed')}
    rows=data['records'];keys=[(r['batch'],r['operation'],r['variant'],r.get('lengths')) for r in rows]
    require(len(keys)==len(wanted) and set(keys)==wanted, 'primitive coverage incomplete/duplicate')
    summaries=[]
    for row in rows:
        passed=numeric(row,gate)
        if row['operation']=='attention':
            passed &= row.get('byte_equal') is True and row.get('reference_nonzero') is True
        require(type(row['accepted']) is bool and row['accepted']==passed, 'primitive acceptance mismatch')
        if passed:
            summaries.append(dict(batch=row['batch'],operation=row['operation'],variant=row['variant'],
                lengths=row.get('lengths'),**timing(row['timing'],5)))
        else:require('timing' not in row,'failed primitive reports accepted timing')
    for batch in (16,32,64):
        for variant in HEADS:
            matching=[r for r in data['dispatches'] if r.get('kernel')=='large_head' and r.get('batch')==batch and r.get('variant')==variant]
            require(len(matching)==3,'head primitive dispatches missing')
            for row in matching:dispatch(row,'large_head',batch,variant)
        for kernel in ('attention64_forward','attention64_combine'):
            matching=[r for r in data['dispatches'] if r.get('kernel')==kernel and r.get('batch')==batch]
            require(len(matching)==6,'attention primitive dispatches missing')
            for row in matching:dispatch(row,kernel,batch)
    require(len(summaries)==51, 'some primitive candidates failed; no complete primitive acceptance')
    return dict(cases=len(rows),accepted=len(summaries),timings=summaries,
                scope='Controlled nonzero operators; not full-model or end-to-end speedup')


def run_path(name):
    value=Path(name)
    supplied=value if value.is_absolute() else (STAGE/'raw'/value if len(value.parts)==1 else ROOT/value)
    path=supplied.resolve()
    require(path.parent==STAGE/'raw' and not supplied.is_symlink(), 'run must be a direct stage raw directory')
    return path


def function_ast(path,names):
    nodes={node.name:ast.dump(node,include_attributes=False) for node in ast.parse(path.read_text()).body
           if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef))}
    require(set(names)<=set(nodes), 'executed probe functions missing')
    return {name:nodes[name] for name in names}


def guarded(name,mode):
    from verify_delivery import verify_guarded_candidate_run
    from bind_artifacts import artifact_paths
    path=run_path(name)
    current={str(p.relative_to(ROOT)) for p in (STAGE/'src').glob('*.py')}
    current |= {'src/fixed_pool.py','src/masked_pool.py','src/pool_timing.py',
        'scripts/pool_full_task.py','scripts/masked_pool_probe.py','scripts/diagnostic_checks.py',
        'scripts/bind_artifacts.py',str((STAGE/'scripts/profiles.py').relative_to(ROOT))}
    verify_guarded_candidate_run(str(path.relative_to(ROOT)),current)
    source=read(path/'source-manifest.json');inputs=read(path/'input-manifest.json')
    require(all(str(ROOT/p) in source for p in current), 'scientific source omitted from launch manifest')
    probe=STAGE/'scripts/probe_large.py'; archived=path/'source-snapshot'/probe.relative_to('/')
    functions=['metric','passes','graph_capture','paired_time','load',mode]
    require(function_ast(probe,functions)==function_ast(archived,functions), 'executed scientific probe function changed')
    for p in [STAGE/'scripts/launch_large.py',STAGE/'scripts/payload_large.py']:
        require(str(p) in source,'launcher/payload missing from immutable source snapshot')
    artifacts=list(artifact_paths())+[p for folder in (STAGE/'build',ROOT/'raw/.masked-build')
        for p in folder.rglob('*') if p.is_file() and p.suffix in ('.json','.so','.cu','.cubin','.ptx')]
    for p in artifacts:
        require(str(p) in source and str(p) in inputs and source[str(p)]==inputs[str(p)]==digest(p),
                'precompiled artifact is not sealed: '+str(p))
    require(str(ROOT/'reports/numerical-contract.json') in inputs, 'numerical contract not input-bound')
    return path


def attention_build():
    from build_attention import expand_parameters
    folder=STAGE/'build/attention64';data=read(folder/'build.json')
    require(data['status']=='compiled' and data['max_batch']==64 and data['row_parameter_bytes']==464
            and data['parameter_bytes']==29696 and data['gpu_execution'] is False, 'B64 attention build incomplete')
    require(digest(data['frozen_manifest'])==data['frozen_manifest_sha256'], 'frozen attention recipe changed')
    require(set(data['records'])=={'forward','combine'}, 'attention binary inventory incomplete')
    for name,row in data['records'].items():
        source=Path(row['frozen_source']);ptx=folder/(name+'.ptx');binary=folder/(name+'.cubin')
        require(row['returncode']==0 and row['arithmetic_change'] is False
            and digest(source)==row['frozen_sha256'] and digest(ptx)==row['ptx_sha256']
            and digest(binary)==row['cubin_sha256'], 'attention build hash/returncode mismatch')
        require(ptx.read_text()==expand_parameters(source.read_text(),row['entry']), 'attention transform changed arithmetic')
    return data


def verify_primitives(name):
    path=guarded(name,'primitives');attention_build()
    summary=primitives_data(read(path/'primitive-results.json'),limits())
    for operation,variants in [('head',HEADS),('out',PROJECTS),('w2',PROJECTS),('ffn',PROJECTS)]:
        for variant in variants:
            text=(path/f'{operation}-{variant}.ptx').read_text()
            require('mma.sync' in text and '.bf16' in text, 'representative BF16 Tensor Core PTX missing')
    return summary


def verify_replay(name,profile):
    path=guarded(name,'replay');attention_build()
    data=read(path/'replay-results.json')
    binary=read(ROOT/'raw/.masked-build/build.json')['binary_sha256']
    require(all(graph['qkv_binary_sha256']==binary for row in data['records'] for graph in row['graphs']),
            'replay used a different masked QKV binary')
    return replay_data(data,profile,limits())


def scoped_dispatches(path,profile):
    data=read(path/'large-dispatches.json')
    require(data.get('profile')==profile and data.get('scope') and isinstance(data.get('records'),list),
            'single-profile dispatch receipt missing')
    rows=data['records'];spec=PROFILES[profile]
    for row in rows:
        require(row.get('profile')==profile,'dispatch attributed to another profile')
        batch=row['batch'];require(type(batch) is int and 1<=batch<=64,'invalid dispatch batch')
        kernel=row['kernel']
        if kernel.startswith('attention64_'):
            require(spec['attention'] and kernel in ('attention64_forward','attention64_combine'),'unexpected attention dispatch')
            dispatch(row,kernel,batch)
        elif kernel=='large_head':
            require(spec['head'] and batch>16,'unexpected large head dispatch')
            variant=('m32n256' if batch<=32 else 'm64n128') if spec['head']=='adaptive' else spec['head']
            dispatch(row,kernel,batch,variant)
        else:
            require(kernel in {'large_tc_'+op for op in spec['operations']} and batch>=32,'unexpected TC branch')
            dispatch(row,kernel,batch,spec['projection'])
    for batch in (32,64):
        required=expected_dispatches(profile,batch)
        for kernel,b,variant in set(required):
            require(any(r['kernel']==kernel and r['batch']==b for r in rows), 'required B32/B64 branch did not execute')
    return dict(profile=profile,submissions=len(rows),scope=data['scope'])


def verify_correctness(name,profile):
    from verify_direct import correctness_proof
    path=guarded(name,'correctness');data=read(path/'pool-results.json')
    require(data['large_batch_profile']==profile,'correctness profile mismatch')
    proof=correctness_proof(data,limits())
    require(proof['masked'] and proof['teacher_steps']==1536,'masked lifecycle proof incomplete')
    proof['dispatch']=scoped_dispatches(path,profile)
    return proof


def full_masked_build(path,graphs,summary_record):
    from verify_direct import masked_build,graph_records
    if path.name not in ('full-baseline-s0','full-ffn-s0'):
        masked_build(path,graphs,summary_record)
        return dict(mode='strict_per_run_sealing')
    require(path==STAGE/'raw'/path.name,'historical run location changed')
    require(digest(path/'source-manifest.json')=='e88dfeba73eebdca5076085ac3a24f33d4c25d6c25e6a5a64a09a9a440001623',
            'historical manifest identity changed')
    directory=ROOT/'raw/.masked-build'
    pins={directory/'build.json':'bc9dcfe40bc5854bc367284d6ccf53a91d32ad170608db69518d60dd893de44e',
          directory/'qkv_masked.cu':'e06e48b77f66da3a03bd604e6c89ec2c05ae2f27025175a53f3f37d572c92d30',
          directory/'qkv_masked.so':'b9616d7f7948df6ab624d2c9a1a51697518ea7913a066dbe5e43d7bc802ceb3a',
          ROOT/'scripts/build_masked_qkv.py':'9c83bdec9b1ab13d2b5aa5e786010230bb606ec9130969b4c41de45e3a18ec7b'}
    source=read(path/'source-manifest.json');inputs=read(path/'input-manifest.json')
    snapshot=path/'source-snapshot'
    for artifact,sha in pins.items():
        require(digest(artifact)==sha and source.get(str(artifact))==sha
            and digest(snapshot/artifact.relative_to('/'))==sha,'historical artifact/source identity changed')
        if artifact.parent==directory:
            require(inputs.get(str(artifact))==sha,'historical masked artifact not input-sealed')
    record=read(directory/'build.json')
    require(record==summary_record and record['status']=='compiled' and record['returncode']==0
            and record['gpu_execution'] is False,'historical masked build receipt mismatch')
    require(Path(record['binary'])==directory/'qkv_masked.so'
        and Path(record['generated_source'])==directory/'qkv_masked.cu'
        and record['binary_sha256']==pins[directory/'qkv_masked.so']
        and record['generated_sha256']==pins[directory/'qkv_masked.cu'],'historical masked build paths/hashes changed')
    parent=ROOT.parent/'native_batch_continuous_20261128/src/cuda/qkv.cu'
    require(record['frozen_source']==str(parent)
        and record['frozen_sha256']=='6a26391c346e87bf729d1a2b4a91bf1a4df09a50deb58601fa88d7c892b48374'
        and digest(parent)==record['frozen_sha256'] and str(parent) not in source,
        'historical missing-parent qualification no longer matches')
    flags=ROOT.parent/'native_batch_continuous_20261128/src/build.py'
    require(record['frozen_build_source']==str(flags)
        and record['frozen_build_sha256']=='096f4aff5fae65b5a65e8e37b386e4cf073855aadbbdf18f406db430d5bf6f77'
        and source.get(str(flags))==record['frozen_build_sha256']
        and digest(flags)==record['frozen_build_sha256'],'historical frozen build flags changed')
    archived=snapshot/(ROOT/'scripts/build_masked_qkv.py').relative_to('/')
    tree=ast.parse(archived.read_text())
    transforms=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='transform']
    require(len(transforms)==1,'historical transform missing')
    namespace={}
    exec(compile(ast.Module(body=transforms,type_ignores=[]),str(archived),'exec'),namespace)
    generated=snapshot/(directory/'qkv_masked.cu').relative_to('/')
    require(namespace['transform'](parent.read_text()).encode()==generated.read_bytes(),
            'historical transform does not reproduce sealed generated source')
    graph_records(graphs,masked=True,binary=record['binary_sha256'])
    return dict(mode='qualified_historical_qkv_parent_reconciliation',
        run=path.name,parent_sha256=record['frozen_sha256'],generated_sha256=record['generated_sha256'],
        limitation='Original qkv.cu parent was NOT monitored in this run. Its current pinned bytes reproduce the sealed generated source using the archived pinned transform; this is not original per-run parent sealing.')


def verify_full(name,profile):
    from pool_full_task import validate_result
    from verify_direct import pool_statistics
    path=guarded(name,'full');summary=read(path/'full-results.json')
    require(summary['status']=='single_arm_full_horizon_complete' and len(summary['arms'])==1
            and summary['large_batch_profile']==profile
            and summary['large_batch_configuration']==json.loads(json.dumps(PROFILES[profile])), 'full profile/configuration mismatch')
    config=summary['configuration'];arm=summary['arms'][0]
    require(config['arm']==arm['arm']=='pool' and config['pool_size']==64 and config['backend']=='native'
            and summary['scheduler_variant']=='masked_fixed_slots','full workload candidate changed')
    result=read(path/arm['result']);inputs=read(path/arm['inputs'])
    offset=config['seed_offset']
    require(type(offset) is int and 0<=offset<=1_000_000_000
        and arm['path_seeds']==[seed+offset for seed in range(20261022,20261038)],
        'full-task seed offset mapping changed')
    validate_result(result,inputs,arm['path_seeds'])
    require(arm['seconds']==result['seconds'] and arm['events']==result['events']
            and close(arm['events_per_second'],result['events']/result['seconds']), 'full timing summary mismatch')
    require(result['lazy_pool_capture_included'] is True and result['pool_size']==config['pool_size']
        and result['backend']==config['backend'],'pool backend/capture scope mismatch')
    pool_statistics(result['pool_statistics'],masked=True,logical=result['native_logical_row_steps'],
                    replays=result['graph_replays'],graphs=result['graph_records'])
    build_proof=full_masked_build(path,result['graph_records'],summary['masked_qkv_build'])
    clean=read(path/'pool/repeat-1/pool-cleanup.json')
    require(clean['bound_empty'] is True and clean['statistics']['active_slots']==0
        and clean['statistics']['slot_admissions']==clean['statistics']['slot_releases'], 'full pool slots not released')
    return dict(profile=profile,seconds=result['seconds'],events=result['events'],
        events_per_second=result['events']/result['seconds'],dispatch=scoped_dispatches(path,profile),
        masked_build_provenance=build_proof,
        scope='One complete full-task run; no repeated speedup or IC claim')


def retained_failures():
    failures=[]
    for guard in sorted((STAGE/'raw').glob('*/guard.jsonl')):
        terminal=[json.loads(line) for line in guard.read_text().splitlines() if json.loads(line).get('event')=='terminal']
        if terminal and (terminal[-1].get('normal') is not True or terminal[-1].get('clean') is not True):
            failures.append(dict(run=str(guard.parent.relative_to(ROOT)),terminal=terminal[-1]))
    return failures


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--primitives',default='primitives-v4')
    parser.add_argument('--replay',default='replay-sweep-v1')
    parser.add_argument('--profile',default='wide-ffn',choices=tuple(PROFILES))
    parser.add_argument('--correctness')
    parser.add_argument('--full')
    args=parser.parse_args()
    require(not args.full or args.correctness,'full verification also requires selected-profile correctness run')
    result=dict(status='verified_available_evidence',primitives=verify_primitives(args.primitives),
        replay=verify_replay(args.replay,args.profile),retained_failed_runs=retained_failures())
    if args.correctness:result['correctness']=verify_correctness(args.correctness,args.profile)
    if args.full:result['full']=verify_full(args.full,args.profile)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':main()
