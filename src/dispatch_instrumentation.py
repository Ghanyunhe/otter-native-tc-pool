"""Time dispatch without replacing a sampler's instance method."""
import time


def dispatch_requests(paths, send, *, queued, timings, clock=time.perf_counter):
    pending = []
    for path in paths:
        request = path['request']
        if request is None:
            continue
        operation, values = request
        if operation not in ('_start', '_sample'):
            continue
        start = clock()
        result = getattr(path['runner'], operation)(*values)
        if operation == '_sample':
            path['rng'], path['mask'] = values[2], values[1]
            timings['sampling'] += clock() - start
        if queued:
            pending.append((path, result))
        else:
            send(path, result)
    for path, result in pending:
        send(path, result)
