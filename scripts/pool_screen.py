"""Measure batch capacity and full-model graph throughput, not pool correctness."""
import gc
import json
import sys
import time


def timed(torch, function, steps, batch, context, repeat):
    torch.cuda.synchronize()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    wall = time.perf_counter()
    start.record()
    for i in range(steps):
        function(i)
    end.record()
    enqueued = time.perf_counter()
    end.synchronize()
    finished = time.perf_counter()
    return dict(wall_ms=(finished-wall)*1000, gpu_interval_ms=start.elapsed_time(end),
        enqueue_ms=(enqueued-wall)*1000, sync_wait_ms=(finished-enqueued)*1000,
        steps=steps, batch=batch, context=context, repeat=repeat)


def run(output):
    from launch_diagnosis import ROOT, ACCEPTED, MODEL_ROOT
    from payload_pool import write_json
    sys.path[:0] = [str(ACCEPTED.parent / 'src'), str(ROOT / 'src')]
    import torch
    import native16 as native
    from common import load
    from native_graph16 import NativeGraph
    from head_optimization import SharedHead
    from joint_binning.decode_optimizations import configure
    from joint_binning.decode_v1_sampling_graph import GraphRollingInference
    from joint_binning.rolling_book import EncodedState
    from tensorcore_linear import batch_projections
    import fixed_rows16

    original_attention = fixed_rows16.attention
    def chunked_attention(q, k, v, *, cache_seqlens, **kwargs):
        return torch.cat([original_attention(q[i:i+16], k[i:i+16], v[i:i+16],
            cache_seqlens=cache_seqlens[i:i+16], **kwargs)
            for i in range(0, q.shape[0], 16)], dim=0)
    fixed_rows16.attention = chunked_attention

    model, data, identity = load()
    configure(model, json.loads((MODEL_ROOT / 'fast_config.json').read_text())['kernels'])
    class ChunkedHead:
        def __getitem__(self, grid):
            batch = grid[1]
            def launch(source, weight, output, **kwargs):
                head = SharedHead()
                for i in range(0, batch, 16):
                    size = min(16, batch - i)
                    head[(192, size)](source[i:i+size], weight, output[i:i+size], **kwargs)
            return launch
    native._head_rows = ChunkedHead()
    sample = data.load(0)
    result = dict(status='in_progress', model_identity=identity, rows=[],
                  limitation='Identical rows and fixed contexts; B16 attention chunks; not rolling workload or pool evidence')
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for context in (128, 4096):
            runner = GraphRollingInference(model, lob_budget=data.identity['lob_budget'],
                context_length=16384, cuda_graph=False, temperature=1.0, top_k=None)
            _, base = runner._start(EncodedState(sample['prefix'][1:context-1], sample['anchor_gap_ms']), torch.device('cuda:0'))
            token_ids = json.loads((ROOT / 'raw/diagnosis-final-v1' / f'reference-tokens-{context}.json').read_text())
            for batch in (16, 32, 64):
                torch.cuda.reset_peak_memory_stats()
                packed = native.merge([base] * batch)
                tokens = [torch.tensor([t] * batch, device='cuda', dtype=torch.long) for t in token_ids]
                with batch_projections(native, torch, 'triton'):
                    graph = NativeGraph(model, packed, tokens[0])
                for repeat in range(3):
                    def replay(i):
                        graph.tokens.copy_(tokens[i % len(tokens)])
                        graph.graph.replay()
                        graph.cache._length += 1
                    row = timed(torch, replay, 32, batch, context, repeat=repeat)
                    row['max_allocated_bytes'] = torch.cuda.max_memory_allocated()
                    row['max_reserved_bytes'] = torch.cuda.max_memory_reserved()
                    result['rows'].append(row)
                    write_json(output / 'pool-progress.json', result)
                del graph, packed, tokens
                gc.collect(); torch.cuda.empty_cache()
            del base, runner
    result['status'] = 'screen_complete'
    write_json(output / 'pool-results.json', result)
