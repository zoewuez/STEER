"""Settings for the Robomimic diffusion-policy experiments."""
from steer import DEFAULT_M, DEFAULT_STEPS, default_lam_end, default_nfe

# STEER
STEPS = DEFAULT_STEPS
M = DEFAULT_M
LAM1 = 0.8
LAM_END = default_lam_end(LAM1)
SPACING = 'linear'
NFE = default_nfe(M, STEPS)

# evaluation
TASKS = ['can', 'square', 'tool_hang']
SUBSAMPLE = {'can': 0.1, 'square': 0.75, 'tool_hang': 0.75}
HORIZON = {'can': 400, 'square': 400, 'tool_hang': 700}
SEEDS = [0, 1, 2, 3, 4]
N_ROLLOUTS = 50
CREPE_GAP = 4

# the reported table: (method, requested NFE). CREPE / SMC / FKC cannot hit 400 exactly and land just below;
# each run records the NFE it actually spent.
TABLE_ROWS = [('tsr', 100), ('tsr', NFE), ('crepe', NFE), ('smc', NFE), ('fkc', NFE), ('steer', NFE)]
BUDGETS = sorted({nfe for _, nfe in TABLE_ROWS})
METHODS = ['baseline', 'tsr', 'steer', 'smc', 'crepe', 'fkc']
