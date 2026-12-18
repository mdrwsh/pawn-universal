import sys

def _load_backend():
    try:
        import mlx.core
        return 'mlx'
    except ImportError:
        return 'torch'

BACKEND = _load_backend()

if BACKEND == 'mlx':
    from pawn.model_mlx import *
else:
    from pawn.model_torch import *
