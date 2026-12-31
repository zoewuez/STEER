"""Settings for the 40-mode Gaussian-mixture experiments."""
from steer import DEFAULT_M, DEFAULT_STEPS, default_nfe, default_replicas

# target
TARGET = dict(d=2, n_mixes=40, loc_scaling=40.0, log_var_scaling=1.0, seed=0)
LAM = 1 / 3
BETA = 1 / LAM
BOUNDS = (-1.3 * TARGET['loc_scaling'], 1.3 * TARGET['loc_scaling'])

# STEER
STEPS = DEFAULT_STEPS
M = DEFAULT_M
LAM1 = LAM
SPACING = 'linear'


def lam_end(m=M, lam1=LAM1):
    """Hottest temperature. The toy's budget buys replicas, so the ladder grows hotter with m; this agrees
    with the shared rule 0.5 + 2 * lam1 at m = 4, the reported budget."""
    return lam1 * m / 2 + 0.5


LAM_END = lam_end(M)

# budgets and sampling
NFE = default_nfe(M, STEPS)
BUDGETS = [200, 400, 800, 1600]
BATCH, N_BATCHES = 500, 100
N = BATCH * N_BATCHES
N_TRUTH = 50000
SEEDS = [1, 50, 100, 150, 200]

# baselines, tuned at a fixed budget
CREPE = dict(gap=20, n_ladders=25)
SMC_STEPS = 201
FKC_STEPS = 51

# learned score
TRAIN_STEPS = 200000
CHECKPOINT = 'checkpoints/gmm40_denoiser.pt'

METHODS = ['STEER', 'TSR', 'CREPE', 'SMC', 'FKC']


def ladder_of(nfe):
    """(M, lam1, lam_end, steps) for a STEER run at this budget."""
    m = default_replicas(nfe, STEPS)
    return m, LAM1, lam_end(m), STEPS
