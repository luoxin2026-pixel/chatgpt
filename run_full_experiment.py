import os
import numpy as np
import torch

import synthetic_config as cfg
from design_points import make_sampling_points
from gp_true import mean_true, cov_true, sample_gp
from empirical_stats import empirical_mean_cov
from data_processing import build_cov_blocks, train_val_split_blocks, zscore_params
from data_augmentation import augment_high_x
from models import MeanNet, CovNet
from train_utils import MeanDataset, CovDataset, train_mean_net, train_cov_net
from inference import nkgpr_predict, baseline_rbf_predict
from evaluation import rmse, sse
from plots import plot_sampling, plot_cov_diag, plot_prediction

device = "cuda" if torch.cuda.is_available() else "cpu"
print("[Run] device:", device)

# ---------------- Part 1: Generate repeated samples and split indices ----------------
np.random.seed(cfg.SEED)
torch.manual_seed(cfg.SEED)

X_all = make_sampling_points()

mu_true_all = mean_true(X_all)
K_true_all = cov_true(X_all)

Y_draws = sample_gp(X_all, n_draws=cfg.N_DRAWS, seed=cfg.SEED)  # (N_ALL, R)
y_one = Y_draws[:, 0].copy()  # shown only for visualization

# Split condition/train indices FIRST.
n = X_all.size
cond_idx = np.arange(0, n, cfg.COND_STRIDE, dtype=int)
mask = np.ones(n, dtype=bool)
mask[cond_idx] = False
train_idx = np.nonzero(mask)[0]

X_cond_raw = X_all[cond_idx]
X_train_raw = X_all[train_idx]

# Build empirical stats independently on each split.
Y_cond = Y_draws[cond_idx, :]
Y_train = Y_draws[train_idx, :]
mu_cond_obs, K_cond_obs = empirical_mean_cov(Y_cond)
mu_train_obs, K_train_obs = empirical_mean_cov(Y_train)

# Optional global diagnostics only (not used to train/condition).
mu_obs_all, K_obs_all = empirical_mean_cov(Y_draws)
sigma_obs_all = np.sqrt(np.clip(np.diag(K_obs_all), 0.0, np.inf))

mean_rmse = float(np.sqrt(np.mean((mu_obs_all - mu_true_all) ** 2)))
mean_max_abs = float(np.max(np.abs(mu_obs_all - mu_true_all)))
print(f"[Part1] mu_obs vs mu_true: RMSE={mean_rmse:.4g}, max|err|={mean_max_abs:.4g}")
print(f"[Part1] K_obs shape: {K_obs_all.shape}")

# Simplified mean-function posterior: use condition-set sample mean as conditioning values.
y_cond = mu_cond_obs.copy()

print("[Part1] conditioning size:", X_cond_raw.size, "training size:", X_train_raw.size)
assert X_cond_raw.size + X_train_raw.size == cfg.N_ALL
assert X_cond_raw.size == cfg.N_ALL // cfg.COND_STRIDE
assert cfg.N_PRED + X_cond_raw.size == cfg.BLOCK_SIZE, "Need N_PRED + N_COND == BLOCK_SIZE"

# CovNet dataset blocks from training covariance
X_blocks, K_blocks, idx_blocks = build_cov_blocks(
    X_train=X_train_raw,
    K_train=K_train_obs,
    block_size=cfg.BLOCK_SIZE,
    n_blocks=cfg.N_BLOCKS_TOTAL,
    seed=cfg.BLOCK_SEED
)
(COV_X_TR, COV_K_TR), (COV_X_VA, COV_K_VA) = train_val_split_blocks(
    X_blocks, K_blocks, cfg.COV_BLOCK_TRAIN_FRAC, seed=cfg.BLOCK_SEED + 1
)

# z-score parameters (use training X only)
x_mean, x_std = zscore_params(X_train_raw)
print(f"[Part1] x_mean={x_mean:.4g}, x_std={x_std:.4g}")

# ---------------- Part 2: Train MeanNet with augmentation ----------------
# Use empirical mean on training set as supervision, plus augmentation at high-x.
sigma_train = np.sqrt(np.clip(np.diag(K_train_obs), 0.0, np.inf))
X_mean_train_aug_raw, y_mean_train_aug = augment_high_x(
    X=X_train_raw,
    y=mu_train_obs,
    y_sigma=sigma_train,
    high_count=cfg.AUG_HIGH_COUNT,
    multiplier=cfg.AUG_MULTIPLIER,
    seed=cfg.AUG_SEED
)

# Train/val split for MeanNet (random)
rng = np.random.default_rng(cfg.SEED)
perm = rng.permutation(X_mean_train_aug_raw.size)
n_tr = int(0.85 * perm.size)
idx_tr = perm[:n_tr]
idx_va = perm[n_tr:]

MEAN_TR = MeanDataset(X_mean_train_aug_raw[idx_tr], y_mean_train_aug[idx_tr], x_mean, x_std)
MEAN_VA = MeanDataset(X_mean_train_aug_raw[idx_va], y_mean_train_aug[idx_va], x_mean, x_std)

mean_net = MeanNet(hidden=cfg.MEAN_HIDDEN, layers=cfg.MEAN_LAYERS)
mean_net, mean_best = train_mean_net(mean_net, MEAN_TR, MEAN_VA, device=device)
print("[Part2] MeanNet best val:", mean_best)

# ---------------- Part 2: Train CovNet on blocks ----------------
cov_net = CovNet(input_size=cfg.BLOCK_SIZE, hidden=cfg.COV_HIDDEN, layers=cfg.COV_LAYERS, diag_eps=cfg.COV_DIAG_EPS)
COV_TR_DS = CovDataset(COV_X_TR, COV_K_TR, x_mean, x_std)
COV_VA_DS = CovDataset(COV_X_VA, COV_K_VA, x_mean, x_std)
cov_net, cov_best = train_cov_net(cov_net, COV_TR_DS, COV_VA_DS, device=device)
print("[Part2] CovNet best val:", cov_best)

# Save models
if cfg.SAVE_MODELS:
    os.makedirs(cfg.ARTIFACT_DIR, exist_ok=True)
    torch.save(mean_net.state_dict(), os.path.join(cfg.ARTIFACT_DIR, "mean_net.pth"))
    torch.save(cov_net.state_dict(), os.path.join(cfg.ARTIFACT_DIR, "cov_net.pth"))
    print("[Part2] Models saved to:", os.path.abspath(cfg.ARTIFACT_DIR))

# ---------------- Part 3: Inference for mean-function posterior ----------------
# Predict 20 evenly spaced points in [0,3]
x_pred_raw = np.linspace(cfg.X_MIN, cfg.X_MAX, cfg.N_PRED, dtype=np.float64)

# For baseline noise covariance, we need K_obs submatrix on x_total in ORIGINAL order (cond then pred).
x_total_orig = np.concatenate([X_cond_raw, x_pred_raw]).astype(np.float64)
# Build K_noise_total from the big empirical covariance by mapping each x back to its index in X_all.
# Conditioning points are exactly from X_all, prediction points are generally not in X_all.
# For prediction points, we approximate by nearest neighbor on X_all to extract a consistent noise model.
# (This keeps "K_obs as noise" well-defined for baseline; it is not used by NKGPR.)
idx_nn = np.searchsorted(X_all, x_pred_raw)
idx_nn = np.clip(idx_nn, 0, X_all.size - 1)
# improve nearest selection
left = np.clip(idx_nn - 1, 0, X_all.size - 1)
right = idx_nn
choose_left = np.abs(X_all[left] - x_pred_raw) < np.abs(X_all[right] - x_pred_raw)
idx_nn = np.where(choose_left, left, right)

idx_total_in_all = np.concatenate([cond_idx, idx_nn]).astype(int)
K_noise_total = K_obs_all[np.ix_(idx_total_in_all, idx_total_in_all)].copy()
K_noise_total = 0.5 * (K_noise_total + K_noise_total.T)

# NKGPR posterior
x_pred_sorted_n, mu_nkgpr, Sigma_nkgpr, x_sorted_n, mu_sorted_n, K_total_n, idx_cond_sorted_n, idx_pred_sorted_n = nkgpr_predict(
    mean_net=mean_net,
    cov_net=cov_net,
    x_cond_raw=X_cond_raw,
    y_cond=y_cond,
    x_pred_raw=x_pred_raw,
    x_mean=x_mean,
    x_std=x_std,
    device=device
)

# Baseline posterior
x_pred_sorted_b, mu_base, Sigma_base, x_sorted_b, Sigma_total_b, idx_cond_sorted_b, idx_pred_sorted_b = baseline_rbf_predict(
    x_cond_raw=X_cond_raw,
    y_cond=y_cond,
    x_pred_raw=x_pred_raw,
    K_obs_total=K_noise_total
)

# Align predictions (they should match sorted pred x)
assert np.allclose(x_pred_sorted_n, x_pred_sorted_b)

var_nkgpr = np.clip(np.diag(Sigma_nkgpr), 0.0, np.inf)
var_base = np.clip(np.diag(Sigma_base), 0.0, np.inf)

# Reference target for mean-function prediction.
mu_true_ref = mean_true(x_pred_sorted_n)

# Metrics: compare posterior means against true mean function.
rmse_n = rmse(mu_nkgpr, mu_true_ref)
rmse_b = rmse(mu_base, mu_true_ref)
sse_n = sse(mu_nkgpr, mu_true_ref)
sse_b = sse(mu_base, mu_true_ref)

print(f"[Part3] Compare to TRUE mean function on {cfg.N_PRED} points:")
print(f"        NKGPR   RMSE={rmse_n:.6g}  SSE={sse_n:.6g}")
print(f"        Baseline RMSE={rmse_b:.6g}  SSE={sse_b:.6g}")

# ---------------- Plots ----------------
plot_sampling(X_all, y_one, mu_true_all, mu_obs_all, sigma_obs_all, title_suffix="")
plot_cov_diag(X_all, sigma_obs_all, title_suffix="")
plot_prediction(X_cond_raw, y_cond, x_pred_sorted_n, mu_true_ref, mu_nkgpr, var_nkgpr, mu_base, var_base, title_suffix=" (condition on sample mean)")

# Keep variables visible in PyCharm scientific mode:
# X_all, mu_true_all, mu_obs_all, K_obs_all, X_cond_raw, y_cond, x_pred_raw,
# mu_true_post, mu_nkgpr, mu_base, Sigma_nkgpr, Sigma_base
# You can call plt.show() manually in the console if needed.
