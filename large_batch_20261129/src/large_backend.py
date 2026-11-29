"""Scoped ablations over the delivered masked native slot pool."""
from contextlib import contextmanager
from profiles import PROFILES


@contextmanager
def backend(profile='wide', dispatch_hook=None):
    import fixed_pool
    import native16
    import fixed_rows16
    from large_head import LargeHead
    from large_attention import attention
    from large_projections import batch_projections
    spec=PROFILES[profile]
    # Keep a stable original reference: callers may temporarily replace the
    # public pool_backend symbol to integrate with the unchanged driver.
    original_pool = ORIGINAL_POOL_BACKEND
    with original_pool('native'):
        old_head,old_attention=native16._head_rows,fixed_rows16.attention
        try:
            if spec['head']:
                large={b:LargeHead(('m32n256' if b<=32 else 'm64n128') if spec['head']=='adaptive' else spec['head'],observer=dispatch_hook) for b in (32,64)}
                class Head:
                    def __getitem__(self,grid):
                        return (large[32 if grid[1]<=32 else 64] if grid[1]>16 else old_head)[grid]
                native16._head_rows=Head()
            if spec['attention']:
                fixed_rows16.attention=attention
            with batch_projections(native16,__import__('torch'),operations=spec['operations'],
                                   variant=spec['projection'],min_batch=32,dispatch_hook=dispatch_hook):
                yield
        finally:
            native16._head_rows,fixed_rows16.attention=old_head,old_attention


# Importing fixed_pool itself never initializes CUDA.
from fixed_pool import pool_backend as ORIGINAL_POOL_BACKEND
