"""Short guarded candidate replay. This is not full-task acceptance."""
import json
import os
import gc
import sys
from pathlib import Path


def run(output):
    from launch_diagnosis import ROOT, ACCEPTED, MODEL_ROOT
    from payload_diagnosis import write_json
    sys.path[:0] = [str(ACCEPTED.parent / 'src'), str(ROOT / 'src')]
    import torch
    import native16 as native
    from common import load
    from native_graph16 import NativeGraph, copy_cache
    from head_optimization import SharedHead
    from joint_binning.decode_optimizations import configure
    from joint_binning.decode_v1_sampling_graph import GraphRollingInference
    from joint_binning.rolling_book import EncodedState
    from diagnostic_checks import logit_metrics
    from model_probe import timed
    from tensorcore_linear import batch_projections

    model, data, identity = load()
    configure(model, json.loads((MODEL_ROOT / 'fast_config.json').read_text())['kernels'])
    native._head_rows = SharedHead()
    protocol = json.loads((ROOT / 'scripts/probe_protocol.json').read_text())
    backend = os.environ.get('OTTER_TC_BACKEND', 'torch')
    contract = json.loads((ROOT / 'reports/numerical-contract.json').read_text())['logits']
    sample = data.load(protocol['case'])
    result = dict(status='in_progress', backend=backend, model_identity=identity, checks=[], timings=[], primitives=[], boundaries=[],
                  limitation='Short teacher forcing and Graph timing only, not full-horizon acceptance')
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        from tensorcore_primitive_probe import run_primitives
        result['primitives'] = run_primitives(torch, native, model, backend, output)
        write_json(output / 'candidate-progress.json', result)
        for context in protocol['contexts']:
            runner = GraphRollingInference(model, lob_budget=data.identity['lob_budget'],
                context_length=16384, cuda_graph=False, temperature=1.0, top_k=None)
            _, base = runner._start(EncodedState(sample['prefix'][1:context-1], sample['anchor_gap_ms']), torch.device('cuda:0'))
            token_ids = json.loads((ROOT / 'raw/diagnosis-final-v1' / f'reference-tokens-{context}.json').read_text())
            from tensorcore_boundaries import boundaries
            result['boundaries'].append(dict(context=context, **boundaries(torch,native,model,runner,base,torch.tensor([token_ids[0]],device='cuda',dtype=torch.long),backend,contract)))
            for batch in (4,8,16):
                tokens = [torch.tensor([t] * batch, device='cuda', dtype=torch.long) for t in token_ids]
                packed = native.merge([base] * batch)
                baseline = NativeGraph(model, packed, tokens[0])
                with batch_projections(native, torch, backend):
                    candidate = NativeGraph(model, packed, tokens[0])
                rows = []
                for i in range(256):
                    token = tokens[i % len(tokens)]
                    baseline.tokens.copy_(token); candidate.tokens.copy_(token)
                    baseline.graph.replay(); candidate.graph.replay()
                    baseline.cache._length += 1; candidate.cache._length += 1
                    metrics = logit_metrics(torch, candidate.output, baseline.output)
                    metrics['step'] = i
                    rows.append(metrics)
                    if not metrics['finite'] or metrics['max_abs'] > contract['max_abs'] or metrics['nrmse'] > contract['nrmse'] or metrics['cosine'] < contract['min_cosine']:
                        write_json(output / 'candidate-failure.json', dict(context=context, batch=batch, rows=rows, contract=contract))
                        raise RuntimeError('candidate numerical gate failed')
                positions_equal = bool(torch.equal(candidate.cache._next_lengths, baseline.cache._next_lengths))
                finite_cache = all(bool(torch.isfinite(getattr(layer, field)).all()) for layer in candidate.cache._layers
                                   for field in ('key', 'value', 'raw_key', 'compressed_key', 'compressed_value'))
                from tensorcore_boundaries import cache_checks
                cache_proof=cache_checks(torch,candidate.cache,baseline.cache,packed,contract['nrmse'])
                result['checks'].append(dict(context=context, batch=batch, rows=rows, positions_equal=positions_equal, finite_cache=finite_cache,cache=cache_proof))
                if not positions_equal or not finite_cache:
                    raise RuntimeError('candidate cache check failed')
                for repeat in range(3):
                    for arm, graph in ([('baseline', baseline), ('candidate', candidate)] if repeat % 2 == 0 else [('candidate', candidate), ('baseline', baseline)]):
                        copy_cache(graph.cache, packed)
                        def replay(i):
                            graph.tokens.copy_(tokens[i % len(tokens)])
                            graph.graph.replay()
                            graph.cache._length += 1
                        result['timings'].append(timed(torch, replay, min(32, len(tokens)), batch, context, arm=arm, repeat=repeat))
                write_json(output / 'candidate-progress.json', result)
                del baseline, candidate, packed
                gc.collect(); torch.cuda.empty_cache()
            del base, runner
    result['status'] = 'screen_complete'
    write_json(output / 'candidate-results.json', result)
