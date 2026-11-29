"""Full four-security/64-path workload with isolated fixed-slot scheduling.

Weights, path seeds, rolling arithmetic and both forecast horizons are unchanged.
Graph captures after independent warmup are included in the measured task.
"""
import argparse
import dataclasses
import gc
import json
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
if (HERE / 'src').is_dir():
    sys.path.insert(0, str(HERE / 'src'))
from common import BASE, ROOT, digest, load, write_json
from timing_v8 import clone_initial_prefill, instrument_book, prepare_single_graph

CASES = (0, 1, 2, 3)
SEEDS = tuple(range(20261022, 20261038))
SECURITIES = ('SZ000001', 'SZ300661', 'SH601117', 'SH601766')
PREFIX_LENGTHS = (4098, 2754, 3084, 4098)


def active_count(paths):
    """All admitted unfinished paths, including start/sample/host requests."""
    return sum(p['result'] is None for p in paths)


def start_fresh(method, values):
    """A refresh must not refill an old generation's borrowed pool row in place."""
    if len(values) not in (2, 3):
        raise ValueError('unexpected rolling start arguments')
    return method(*values[:2], reuse_cache=None)


def cohort_admissible(pool_size, active, next_case):
    if pool_size not in (32, 64):
        raise ValueError('pool size must be 32 or 64')
    if not 0 <= active <= pool_size or not 0 <= next_case <= 4:
        raise ValueError('invalid cohort state')
    return next_case < 4 and active + 16 <= pool_size


def make_plan(manifest):
    anchor = manifest['anchor_time_ms']
    return dict(sample_indices=list(CASES), path_seeds=list(SEEDS),
                anchor_time_ms=anchor, horizons_ms=[300000, 1800000],
                absolute_horizons_ms=[anchor + 300000, anchor + 1800000],
                path_count=64, identity='id=case*16+path')


def path_specs(plan, samples, seed_function):
    return [dict(id=case * 16 + path, case=case, path=path, seed=seed,
                 security=SECURITIES[case], source_refs=samples[case]['source_refs'],
                 model_seed=seed_function(seed, samples[case]['source_refs'], 'model'),
                 simulator_seed=seed_function(seed, samples[case]['source_refs'], 'simulator'),
                 horizons_ms=list(plan['absolute_horizons_ms']))
            for case in CASES for path, seed in enumerate(SEEDS)]


def coverage(result, horizons):
    observations = result['observations']
    return {str(h): bool(observations.get(h, observations.get(str(h), {})).get('covered', False))
            for h in horizons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pool-size', type=int, choices=(32, 64), required=True)
    parser.add_argument('--backend', choices=('native', 'triton'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=1)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('repeats must be positive')
    d = args.output
    d.mkdir(parents=True, exist_ok=False)
    import torch
    import native16
    from fixed_pool import PoolScheduler, pool_backend
    from dispatch_instrumentation import dispatch_requests
    from trajectory_strategy3 import coroutine
    from cache_compare_retry import cache_pairs
    from joint_binning import rolling
    from joint_binning.rolling_book import RollingBook, EncodedState, NativeSimulatorLibrary
    from joint_binning.frequency import SharedFrequencyConverter
    from joint_binning.decode_v1_sampling_graph import GraphRollingInference
    from joint_binning.decode_optimizations import configure
    from tools.joint_binning.run_rolling_ic import path_seed
    from head_optimization import SharedHead, validate_head

    counts = {}
    class Dispatches:
        def append(self, row):
            key = (row['kernel'], row['batch'])
            counts[key] = counts.get(key, 0) + 1
    native16.DISPATCHES = Dispatches()
    model, data, weights = load()
    configure(model, json.loads((BASE / 'fast_config.json').read_text())['kernels'])
    samples = [data.load(case) for case in CASES]
    for case, sample in enumerate(samples):
        identity = data.manifest['cases'][case]
        if identity['venue'] + identity['security'] != SECURITIES[case] or len(sample['prefix']) != PREFIX_LENGTHS[case]:
            raise ValueError('unexpected prepared case identity/prefix: ' + str(case))
    generation_source = BASE.parent / 'fast-case0/infer/inputs.json'
    generation = json.loads(generation_source.read_text())['generation']
    plan = make_plan(data.manifest)
    specs = path_specs(plan, samples, path_seed)
    write_json(d / 'inputs.json', dict(format='multi-security-v1', generation=generation, plan=plan,
        paths=specs, manifest=data.manifest, manifest_sha256=digest(data.root / 'manifest.json'),
        generation_source_sha256=digest(generation_source), weights=weights,
        policy='fixed_pool', pool_size=args.pool_size, backend=args.backend, token_batch=False,
        source_sha256={str(p.relative_to(ROOT)): digest(p) for p in (ROOT / 'src').glob('*.py')},
        candidate_source_sha256={p.name: digest(p) for p in HERE.glob('*.py')},
        driver_sha256=digest(__file__), internal_guard_seconds=1750, parent_guard_seconds=1770,
        timing_scope='first path construction through all 64 completions and final observations; CUDA sync boundaries; excludes independent warmup and disk serialization'))
    converter = SharedFrequencyConverter.load(data.bins_path)
    library = NativeSimulatorLibrary(BASE / 'lib/otter-native-simulator.so')
    transformed = coroutine(rolling.RollingInference.run, d, host_token=False)
    def make_runner():
        return GraphRollingInference(model, lob_budget=data.identity['lob_budget'],
            context_length=generation['context_length'], cuda_graph=True,
            temperature=generation['temperature'], top_k=generation['top_k'])

    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        torch.cuda.synchronize()
        warm = time.perf_counter()
        runner = make_runner()
        logits, cache = runner._start(EncodedState(samples[0]['prefix'][1:-1], samples[0]['anchor_gap_ms']), torch.device('cuda:0'))
        token = runner._sample(logits, torch.ones(49152, dtype=torch.bool, device='cuda'),
                               torch.Generator(device='cuda').manual_seed(1))
        proof = validate_head(model, cache, token, d / 'head-validation')
        if not proof['exact'] or proof['status'] != 'passed':
            raise RuntimeError('SharedHead byte gate failed')
        native16._head_rows = SharedHead()
        torch.cuda.synchronize()
        warmup_seconds = time.perf_counter()-warm
        write_json(d / 'warmup.json', dict(seconds=warmup_seconds, head_validation=proof,
            graphs=[], pool_graph_capture='lazy; included in measured task seconds'))
        del runner, logits, cache, token
        gc.collect()

        with pool_backend(args.backend):
            for repeat in range(1, args.repeats + 1):
                rd = d / f'repeat-{repeat}'
                rd.mkdir()
                paths, records, arrays = [], [], {}
                engines = {}
                shared, admissions, security_times = {}, [], {}
                stats = dict(source_calls=0, path_clones=0, tensor_byte_checks=0, nonalias_checks=0)
                timings = {k: 0.0 for k in ('prefill', 'decode_host_enqueue', 'sampling',
                    'host_control_and_token_wait', 'cpu_simulator', 'cpu_state', 'final_observation')}
                stream = (rd / 'scheduling.jsonl').open('x')
                def record(row):
                    stream.write(json.dumps(row) + '\n')
                single_preparations = []
                def single_step(p):
                    if p['session']._graph is None:
                        single_preparations.append(dict(id=p['id'], generation=p['starts'],
                            **prepare_single_graph(model, p['session'])))
                    return GraphRollingInference._advance(p['runner'], *p['request'][1])
                scheduler = PoolScheduler(model, args.pool_size, engines, record, single_step)
                def send(p, value):
                    t = time.perf_counter()
                    try:
                        p['request'] = p['generator'].send(value)
                    except StopIteration as end:
                        p['request'] = None
                        p['result'] = dataclasses.asdict(end.value)
                    timings['host_control_and_token_wait'] += time.perf_counter()-t
                def capture_finished():
                    # Capture BEFORE any later graph replay/copy. Keep session alive for Scheduler detach.
                    for p in paths:
                        if p['result'] is None or p['captured']:
                            continue
                        t = time.perf_counter()
                        result = p['result']
                        records.append(dict(**p['spec'], result=result, horizon_covered=coverage(result, p['spec']['horizons_ms']),
                            events=p['events'], refreshes=p['refreshes'],
                            sampler_invocations=p.get('sampler_invocations', 0), kv_advances=p.get('kv_advances', 0),
                            book=p['book'].snapshot(),
                            book_rng=p['book']._rng.bit_generator.state))
                        c = p['session']
                        values = {name: a.detach().cpu().clone() for name, a, _ in cache_pairs(c, c)}
                        values.update(rng=p['rng'].get_state().cpu().clone(), mask=p['mask'].cpu().clone())
                        arrays[p['id']] = dict(length=c.length, values=values)
                        p['captured'] = True
                        p['book'].close()
                        p['book'] = None
                        p['generator'] = p['runner'] = p['rng'] = p['mask'] = None
                        timings['final_observation'] += time.perf_counter()-t
                        case = p['spec']['case']
                        if sum(q['captured'] for q in paths if q['spec']['case'] == case) == 16:
                            torch.cuda.synchronize()
                            security_times[str(case)]['completed_seconds'] = time.perf_counter()-begun
                            security_times[str(case)]['latency_seconds'] = security_times[str(case)]['completed_seconds'] - security_times[str(case)]['admitted_seconds']
                            print('security_complete',case,security_times[str(case)],flush=True)
                def admit(case):
                    security_times[str(case)] = dict(security=SECURITIES[case], admitted_seconds=time.perf_counter()-begun)
                    for spec in specs[case*16:(case+1)*16]:
                        t = time.perf_counter()
                        book = RollingBook.from_sample(samples[case]['simulator'], library=library,
                            converter=converter, seed=spec['simulator_seed'])
                        timings['cpu_simulator'] += time.perf_counter()-t
                        instrument_book(book, timings)
                        runner = make_runner()
                        encoded = EncodedState(samples[case]['prefix'][1:-1], samples[case]['anchor_gap_ms'])
                        p = dict(id=spec['id'], seed=spec['seed'], spec=spec, book=book, runner=runner,
                            session=None, request=None, events=[], refreshes=[], starts=0, result=None,
                            generator=None, rng=None, mask=None, captured=False)
                        paths.append(p)
                        def event(value, p=p): p['events'].append(dataclasses.asdict(value))
                        def refresh(segment, clock, state, p=p):
                            p['refreshes'].append(dict(segment=segment, time_ms=clock,
                                codes=state.state_codes.tolist(), gap=state.anchor_gap_ms))
                        def start(*values, p=p, case=case, method=runner._start):
                            t = time.perf_counter()
                            if p['starts'] == 0:
                                if case not in shared:
                                    shared[case] = method(*values)
                                    stats['source_calls'] += 1
                                value = clone_initial_prefill(*shared[case], rd, p['id'], stats)
                            else:
                                value = start_fresh(method, values)
                            p['session'] = value[1]
                            p['starts'] += 1
                            timings['prefill'] += time.perf_counter()-t
                            return value
                        def advance(*values, method=runner._advance):
                            t = time.perf_counter()
                            value = method(*values)
                            timings['decode_host_enqueue'] += time.perf_counter()-t
                            return value
                        runner._start, runner._advance = start, advance
                        kwargs = dict(horizons_ms=spec['horizons_ms'], max_events=generation['max_events'],
                            seed=spec['model_seed'], initial_state=encoded, on_event=event, on_refresh=refresh)
                        p['generator'] = transformed(runner, book, **kwargs)
                        send(p, None)
                    admissions.append(dict(case=case, active=active_count(paths), seconds=time.perf_counter()-begun))
                    record(dict(kind='cohort_admission', **admissions[-1]))
                    print('cohort_admission',admissions[-1],flush=True)
                def guard():
                    if time.perf_counter()-begun > 1750:
                        raise TimeoutError('multi64 internal 1750s guard (parent guard 1770s)')
                try:
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    begun = time.perf_counter()
                    next_case = iteration = maximum = 0
                    while next_case < 4 or active_count(paths):
                        guard()
                        while cohort_admissible(args.pool_size, active_count(paths), next_case):
                            admit(next_case)
                            next_case += 1
                            maximum = max(maximum, active_count(paths))
                        for p in paths:
                            if p['request'] is not None and p['request'][0] == '_sample':
                                p['sampler_invocations'] = p.get('sampler_invocations', 0) + 1
                        dispatch_requests(paths, send, queued=True, timings=timings)
                        capture_finished()
                        t = time.perf_counter()
                        outputs = scheduler.advance(paths, iteration, exercise=False)
                        timings['decode_host_enqueue'] += time.perf_counter()-t
                        # Only now has Scheduler detached finished rows from reusable engine storage.
                        bound_ids = {p['id'] for entry in scheduler.bound.values() for p in entry['paths']}
                        for p in paths:
                            if p['captured'] and p['id'] not in bound_ids:
                                p['session'] = None
                        for p, logits in outputs:
                            send(p, logits)
                        capture_finished()
                        # No further first-prefill clones needed after the whole cohort has started.
                        for case in list(shared):
                            if sum(p['starts'] > 0 for p in paths if p['spec']['case'] == case) == 16:
                                del shared[case]
                        iteration += 1
                        if iteration % 5000 == 0:
                            progress = dict(iteration=iteration,elapsed=time.perf_counter()-begun,
                                admitted_securities=next_case,complete_paths=sum(p['captured'] for p in paths),
                                active_paths=active_count(paths))
                            print('multi_progress',json.dumps(progress),flush=True)
                            write_json(rd/'progress.json',progress)
                    torch.cuda.synchronize()
                    seconds = time.perf_counter()-begun
                    guard()
                    allocator = dict(allocated_bytes=torch.cuda.memory_allocated(), reserved_bytes=torch.cuda.memory_reserved(),
                        max_allocated_bytes=torch.cuda.max_memory_allocated(), max_reserved_bytes=torch.cuda.max_memory_reserved())
                    records.sort(key=lambda p: p['id'])
                    write_json(rd / 'trajectories.json', records)
                    torch.save(arrays, rd / 'final-arrays.pt')
                    write_json(rd / 'result.json', dict(status='measured', complete=len(records)==64, path_count=len(records),
                        policy='fixed_pool', pool_size=args.pool_size, backend=args.backend, token_batch=False,
                        seconds=seconds, timings=timings, allocator=allocator,
                        horizon_covered={str(p['id']): p['horizon_covered'] for p in records},
                        all_horizons_covered=all(all(p['horizon_covered'].values()) for p in records),
                        termination_counts={key: sum(p['result']['termination']==key for p in records)
                            for key in sorted({p['result']['termination'] for p in records})},
                        events=sum(p['result']['events'] for p in records), per_security=security_times,
                        admissions=admissions, maximum_active_paths=maximum,
                        migrations=scheduler.migrations,
                        graph_replays=scheduler.replays,
                        actual_native_replay_batches=dict(scheduler.actual_batches),
                        native_logical_row_steps=scheduler.native_row_steps,
                        single_remaining_frozen_a_steps=scheduler.single_steps,
                        native_singleton_steps=scheduler.statistics()['native_singleton_steps'],
                        shared_initial_prefill=stats, single_graph_preparations=single_preparations,
                        token_transfer=None, pool_statistics=scheduler.statistics(),
                        startup_seconds=warmup_seconds,
                        lazy_pool_capture_included=True,
                        cuda_synchronized_boundaries=True, final_observation_included=True,
                        phase_semantics='host intervals; simulator/state overlap host control; not GPU kernel durations',
                        graph_records=[e.record() for pool in engines.values() for e in pool]))
                except BaseException:
                    write_json(rd / 'failure.json', dict(error=traceback.format_exc()))
                    raise
                finally:
                    try:
                        scheduler.release()
                        write_json(rd / 'pool-cleanup.json', dict(bound_empty=not scheduler.bound,
                            statistics=scheduler.statistics()))
                        if scheduler.bound:
                            raise RuntimeError('pool release retained path bindings')
                    finally:
                        stream.close()
                        for p in paths:
                            if p['book'] is not None:
                                p['book'].close()
                        shared.clear()
                        paths.clear()
                        gc.collect()
    write_json(d / 'dispatches.json', [dict(kernel=k[0], batch=k[1], count=v) for k,v in counts.items()])


if __name__ == '__main__':
    main()
