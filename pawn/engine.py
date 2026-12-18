from pawn.model import BACKEND

if BACKEND == 'mlx':
    from pawn.engine_mlx import *
else:
    from pawn.engine_torch import *
