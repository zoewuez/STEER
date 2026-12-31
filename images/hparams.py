"""Settings for the text-to-image experiments (FLUX.1-dev, SD3)."""
from steer import DEFAULT_M, default_lam_end

# schedule and budget. Images are the one domain that does not follow NFE = M * 100: a 1024x1024
# transformer step is far too expensive, so the schedule keeps its usual STEPS and the budget is M * STEPS.
STEPS = 29
M = DEFAULT_M
NFE = M * STEPS
SPACING = 'linear'

# temperatures
LAM = 0.95
LAM_END = default_lam_end(LAM)
LAMS = [0.90, 0.95, 1.05]
SEEDS = [0, 50, 100, 150, 200]
METHODS = ['steer', 'tsr', 'smc']

# models
FLUX_PATH = 'black-forest-labs/FLUX.1-dev'
SD3_PATH = 'stabilityai/stable-diffusion-3-medium-diffusers'
SIZE = 1024
FLUX_GUIDANCE = 3.5
GUIDANCE = 7.5

# evaluation
N_PROMPTS = 10000
PROMPTS = 'data/coco10k.csv'
REAL_DIR = 'data/coco_val2014'
