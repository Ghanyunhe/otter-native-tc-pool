"""CPU-only validation for bounded, measured diagnostic records."""
import math


def validate_protocol(p):
    if p.get('protocol') != 'OTTER-DIAGNOSIS-20261129-v1' or p.get('case') != 0:
        raise ValueError('unsupported diagnostic protocol/case')
    if p.get('batches') != [16, 8, 4, 1] or p.get('contexts') != [128, 4096]:
        raise ValueError('fixed batch/context coverage required')
    for name, low, high in [('steps', 8, 64), ('repeats', 3, 5), ('warmup', 1, 8)]:
        if type(p.get(name)) is not int or not low <= p[name] <= high:
            raise ValueError('invalid bounded ' + name)
    if type(p.get('seed')) is not int or not 0 <= p['seed'] < 2**63:
        raise ValueError('invalid seed')
    return p


def validate_window(row):
    for key in ('wall_ms', 'gpu_interval_ms', 'enqueue_ms', 'sync_wait_ms'):
        value = row.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError('invalid measured interval: ' + key)
    if row.get('steps', 0) <= 0 or row.get('batch') not in (1, 4, 8, 16):
        raise ValueError('missing window work')
    # Device intervals may overlap host enqueue/wait; they are never added to wall.
    if row['sync_wait_ms'] > row['wall_ms'] + 0.1:
        raise ValueError('wait exceeds enclosing wall interval')
    return row


def require_measured(result):
    if result.get('status') != 'measured' or result.get('gpu_execution') is not True:
        raise ValueError('real GPU measurements required')
    expected = {(n, b) for n in (128, 4096) for b in (16, 8, 4, 1)}
    rows = result.get('windows', [])
    if {(r.get('context'), r.get('batch')) for r in rows} != expected:
        raise ValueError('incomplete real-model coverage')
    for row in rows:
        validate_window(row)
    if not result.get('sampling') or not result.get('calibration'):
        raise ValueError('sampling/calibration evidence missing')


def require_complete_diagnosis(result):
    """Evidence completeness, independent of the report's success claim."""
    require_measured(result)
    protocol = validate_protocol(result['protocol'])
    expected = {(c, b) for c in protocol['contexts'] for b in protocol['batches']}
    rows = result['windows']
    identities = [(r['context'], r['batch'], r['repeat']) for r in rows]
    wanted = {(c,b,r) for c,b in expected for r in range(protocol['repeats'])}
    if len(identities) != len(wanted) or set(identities) != wanted:
        raise ValueError('missing or duplicate repeated timing window')
    if any(r['steps'] != protocol['steps'] for r in rows):
        raise ValueError('timing window length mismatch')
    def contexts(name):
        entries = result.get(name, [])
        if len(entries) != 2 or {x['context'] for x in entries} != {128,4096}:
            raise ValueError('incomplete ' + name)
        return entries
    for sample in contexts('sampling'):
        arms = sample['arms']
        for name in ('plain', 'dispatch_repair', 'original_wrapper'):
            arm = arms[name]
            if not arm['valid'] or arm['graph_entries'] != 1 or arm['draws'] != protocol['steps']+1:
                raise ValueError('invalid sampler capture/draw evidence')
            enabled = name != 'original_wrapper'
            if arm['supports'] is not enabled or not any(
                    r['capturing'] and r['fast'] is enabled for r in arm['captured_kernel_branch']):
                raise ValueError('sampling actual capture branch missing')
        repair = sample['comparisons']['dispatch_repair']
        if not repair['tokens_equal'] or not repair['cuda_rng_equal'] or arms['plain']['tokens'] != arms['dispatch_repair']['tokens']:
            raise ValueError('sampler instrumentation changed semantics')
    independent_keys = {'reordered_tokens','reordered_rng','unaffected_tokens','unaffected_rng',
                        'disturbed_rng_changes','graph_per_stream','masks'}
    for sample in contexts('independent_sampling'):
        if sample.get('actual_cuda_streams') is not True or sample.get('paths') != 3 or sample.get('steps') != 32:
            raise ValueError('independent CUDA stream test missing')
        if set(sample['checks']) != independent_keys or not all(v is True for v in sample['checks'].values()):
            raise ValueError('independent RNG checks failed')
    profiles = result.get('graph_profiles', [])
    if len(profiles) != len(expected) or {(r['context'],r['batch']) for r in profiles} != expected:
        raise ValueError('incomplete actual Graph profiling')
    for profile in profiles:
        if profile['method'] != 'cudaEventRecordExternal graph nodes' or not profile['logits_exact'] or not profile['cache_exact']:
            raise ValueError('invalid Graph profile method or parity')
        pairs = profile['pairs']
        if len(pairs) != 6 or {(p['arm'],p['repeat']) for p in pairs} != {(a,r) for a in ('plain','instrumented') for r in range(3)}:
            raise ValueError('profile overhead control missing')
        for pair in pairs:
            validate_window(pair)
        segments = profile['segments']
        if len(segments) != 16 or {s['step'] for s in segments} != set(range(16)):
            raise ValueError('Graph event samples missing')
        for segment in segments:
            values = segment['milliseconds']
            if values.get('total',0) <= 0 or any(not math.isfinite(v) or v < 0 for v in values.values()):
                raise ValueError('invalid Graph event interval')
            if abs(sum(v for k,v in values.items() if k != 'total') - values['total']) > .01:
                raise ValueError('Graph categories overlap or fail to close')
    for calibration in contexts('full_model_calibration'):
        rows = calibration['rows']
        if calibration.get('reference_batch') != 16 or calibration['steps'] != 256 or len(rows) != 256 or {r['step'] for r in rows} != set(range(256)):
            raise ValueError('full-model standard BF16 calibration incomplete')
        if not calibration['same_initial_cache'] or not calibration['positions_equal']:
            raise ValueError('calibration state mismatch')
        for row in rows:
            if row['finite'] is not True or any(not math.isfinite(row[k]) for k in ('max_abs','nrmse','cosine')):
                raise ValueError('nonfinite full-model calibration')
    for name in ('migration','cpu_book'):
        if not result.get(name):
            raise ValueError('missing separate ' + name + ' measurement')
    return result
