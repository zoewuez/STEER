"""Settings for the FoldingDiff protein-backbone experiments."""
from steer import DEFAULT_M, DEFAULT_STEPS, default_lam_end, default_nfe

MODEL = 'wukevin/foldingdiff_cath'

# STEER
STEPS = DEFAULT_STEPS
M = DEFAULT_M
LAM1 = 0.5
LAM_END = default_lam_end(LAM1)
SPACING = 'linear'
NFE = default_nfe(M, STEPS)

# backbones
LENGTHS = {'short': [50, 54, 58, 62, 66], 'medium': [76, 80, 84, 88, 92], 'long': [104, 110, 116, 122, 127]}
LAM1S = [0.5, 0.6, 0.7, 0.8, 0.9]
SEEDS = [0, 50, 100, 150, 200]
MPNN_SEQS = 8
