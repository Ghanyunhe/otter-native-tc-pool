"""Explicit bounded candidates; no dynamic/implicit tuning or promotion."""
PROFILES = {
    'baseline': dict(head=None, attention=False, operations=(), projection='m16n64'),
    'head16': dict(head='m16n256', attention=False, operations=(), projection='m16n64'),
    'head32': dict(head='m32n256', attention=False, operations=(), projection='m16n64'),
    'head64': dict(head='m64n128', attention=False, operations=(), projection='m16n64'),
    'head-best': dict(head='adaptive', attention=False, operations=(), projection='m16n64'),
    'attention': dict(head=None, attention=True, operations=(), projection='m16n64'),
    'wide': dict(head='adaptive', attention=True, operations=(), projection='m16n64'),
    'wide-out': dict(head='adaptive', attention=True, operations=('out',), projection='m32n128'),
    'wide-w2': dict(head='adaptive', attention=True, operations=('w2',), projection='m32n128'),
    'wide-ffn': dict(head='adaptive', attention=True, operations=('ffn',), projection='m32n128'),
    'wide-projections': dict(head='adaptive', attention=True, operations=('out','w2'), projection='m32n128'),
    'wide-tc': dict(head='adaptive', attention=True, operations=('out','w2','ffn'), projection='m32n128'),
}
