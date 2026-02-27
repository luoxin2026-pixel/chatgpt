import numpy as np

# Reproducibility
SEED = 7

# Domain
X_MIN = 0.0
X_MAX = 3.0

# 1) Sampling grid (big observed covariance)
N_ALL = 1200

# Low-x dense, high-x sparse (Pantheon-like)
# Must sum to N_ALL
N_DENSE = 1180   # [0.0, 1.60]
N_MID   = 15    # [1.60, 2.50]
N_SPARSE= 5     # [2.50, 3.00]

DENSE_RANGE = (0.0, 1.60)
MID_RANGE   = (1.60, 2.50)
SPARSE_RANGE= (2.50, 3.00)

# True mean: monotone, near-linear at low x, rapid growth at high x
# mu(x) = d + a*x + b*(exp(c*x)-1)
MU_D = 0.40
MU_A = 0.18
MU_B = 0.06
MU_C = 1.35

# True kernel (fixed): RBF + Matern(3/2) + Periodic
RBF_VAR = 0.55
RBF_ELL = 0.42

MAT32_VAR = 0.35
MAT32_ELL = 0.95

PER_VAR = 0.15
PER_ELL = 0.60
PER_P   = 0.55

# Numerical jitter for true K before Cholesky
K_JITTER = 1e-8

# Monte Carlo draws for empirical mean/cov
# Increase this if mu_obs deviates too much from mu_true.
N_DRAWS = 800

# 2) Conditioning/training split
# Every STRIDE-th point goes to conditioning set.
COND_STRIDE = 15  # 1200/15 = 80 points

# 3) CovNet block training set (from training covariance)
BLOCK_SIZE = 100
N_BLOCKS_TOTAL = 2400    # total blocks cut from training covariance
BLOCK_SEED = 23

# Split blocks into train/val
COV_BLOCK_TRAIN_FRAC = 0.8

# 4) Networks (fixed hyperparameters)
# MeanNet: 1D -> 1D
MEAN_HIDDEN = 64
MEAN_LAYERS = 3
MEAN_LR = 2e-3
MEAN_EPOCHS = 800
MEAN_PATIENCE = 60

# MeanNet augmentation (high-x)
AUG_HIGH_COUNT = 12     # choose top-n x points in training set
AUG_MULTIPLIER = 25     # per point, generate m samples
AUG_SEED = 101

# CovNet: input BLOCK_SIZE -> lower-tri vector -> K
COV_HIDDEN = 192
COV_LAYERS = 3
COV_LR = 8e-4
COV_EPOCHS = 700
COV_PATIENCE = 80
COV_GRAD_CLIP = 1.0
COV_WEIGHT_DECAY = 1e-6

# CovNet numerical stabilization
COV_DIAG_EPS = 1e-6        # added to output covariance diagonal
LOSS_JITTER = 1e-6         # jitter added inside LogDet loss
LOSS_JITTER_MAX = 1e-2     # max jitter during adaptive stabilization
LOSS_JITTER_GROW = 10.0    # multiply jitter if Cholesky fails

# 5) Inference setup
N_PRED = 20  # predict 20 evenly spaced points in [0,3]
# Total points fed to CovNet during inference:
# N_TOTAL = N_COND + N_PRED should equal BLOCK_SIZE=100
# With COND_STRIDE=15 => N_COND=80 and N_PRED=20 so total=100.

# Posterior stabilization
POST_JITTER = 1e-6

# Baseline GP (0 mean + RBF) hyperparameters (fixed)
BASE_RBF_VAR = 1.0
BASE_RBF_ELL = 0.60

# 6) Output
ARTIFACT_DIR = "artifacts_full"
SAVE_ARTIFACTS = True
SAVE_MODELS = True
