"""Settings for the PointMaze planning experiments."""
from steer import default_lam_end

DATASET = 'pointmaze-giant-navigate-v0'
LAM1 = 0.8
LAM_END = default_lam_end(LAM1)
SPACING = 'linear'

NFE = 32                       # score evaluations per candidate plan
PARTICLES = [2, 4, 8, 16]      # N: replicas / particles / ladders
SEEDS = [1, 50, 100, 150, 200]
N_ROLLOUTS = 40
HORIZON = 400
METHODS = ['baseline', 'tsr', 'steer', 'crepe', 'smc', 'fkc']
