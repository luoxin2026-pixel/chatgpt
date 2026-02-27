import numpy as np
import torch
import synthetic_config as cfg
from gp_true import mean_true, cov_true

def _rbf_kernel(x: np.ndarray, var: float, ell: float) -> np.ndarray:
    x = x.reshape(-1, 1)
    d2 = (x - x.T) ** 2
    return var * np.exp(-0.5 * d2 / (ell ** 2))

def gaussian_condition(mu_total: np.ndarray,
                       Sigma_total: np.ndarray,
                       idx_cond: np.ndarray,
                       y_cond: np.ndarray,
                       jitter: float):
    """
    Condition a joint Gaussian on observed subset.
    mu_total: (N,)
    Sigma_total: (N,N)
    idx_cond: indices of conditioning points in total vector
    y_cond: observed values (n_cond,)
    Returns:
      mu_post, Sigma_post for the complement (pred indices)
      and also the full posterior mean for pred indices
    """
    N = mu_total.size
    mask = np.ones(N, dtype=bool)
    mask[idx_cond] = False
    idx_pred = np.nonzero(mask)[0]

    S11 = Sigma_total[np.ix_(idx_cond, idx_cond)]
    S12 = Sigma_total[np.ix_(idx_cond, idx_pred)]
    S22 = Sigma_total[np.ix_(idx_pred, idx_pred)]

    mu1 = mu_total[idx_cond]
    mu2 = mu_total[idx_pred]

    # Solve S11^{-1} (y_cond - mu1)
    S11 = 0.5 * (S11 + S11.T)
    S22 = 0.5 * (S22 + S22.T)
    S11_j = S11 + jitter * np.eye(S11.shape[0])
    L = np.linalg.cholesky(S11_j)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, (y_cond - mu1)))

    mu_post = mu2 + S12.T @ alpha

    # posterior covariance
    v = np.linalg.solve(L, S12)
    Sigma_post = S22 - v.T @ v
    Sigma_post = 0.5 * (Sigma_post + Sigma_post.T)
    return idx_pred, mu_post, Sigma_post

def nkgpr_predict(mean_net,
                  cov_net,
                  x_cond_raw: np.ndarray,
                  y_cond: np.ndarray,
                  x_pred_raw: np.ndarray,
                  x_mean: float,
                  x_std: float,
                  device: str):
    """
    NKGPR posterior for pred points.
    We form x_total = sort([x_cond, x_pred]) of length 100 and feed to CovNet.
    """
    x_total = np.concatenate([x_cond_raw, x_pred_raw]).astype(np.float64)
    order = np.argsort(x_total)
    x_sorted = x_total[order]

    # mapping: original positions -> sorted positions
    n_cond = x_cond_raw.size
    idx_cond_orig = np.arange(n_cond, dtype=int)
    idx_pred_orig = np.arange(n_cond, n_cond + x_pred_raw.size, dtype=int)

    pos_in_sorted = np.empty_like(order)
    pos_in_sorted[order] = np.arange(order.size)

    idx_cond = pos_in_sorted[idx_cond_orig]
    # idx_pred = pos_in_sorted[idx_pred_orig]  # not needed explicitly

    # MeanNet
    mean_net.eval()
    cov_net.eval()
    with torch.no_grad():
        xs = ((x_sorted - x_mean) / x_std).astype(np.float32)
        xs_t = torch.from_numpy(xs).to(device).unsqueeze(0)  # (1,100)
        K_total = cov_net(xs_t).squeeze(0).cpu().numpy().astype(np.float64)

        # mean on sorted points (MeanNet takes (B,1))
        xs1 = torch.from_numpy(xs).to(device).unsqueeze(1)   # (100,1)
        mu_sorted = mean_net(xs1).squeeze(1).cpu().numpy().astype(np.float64)

    # Condition using observed y_cond at conditioning indices (in sorted space)
    idx_pred, mu_post, Sigma_post = gaussian_condition(
        mu_total=mu_sorted,
        Sigma_total=K_total,
        idx_cond=idx_cond,
        y_cond=y_cond,
        jitter=cfg.POST_JITTER
    )

    x_pred_sorted = x_sorted[idx_pred]
    return x_pred_sorted, mu_post, Sigma_post, x_sorted, mu_sorted, K_total, idx_cond, idx_pred

def baseline_rbf_predict(x_cond_raw: np.ndarray,
                         y_cond: np.ndarray,
                         x_pred_raw: np.ndarray,
                         K_obs_total: np.ndarray):
    """
    Baseline GP: 0 mean + RBF kernel. Treat empirical covariance as noise covariance:
      Sigma_total = K_rbf_total + K_obs_total
    Then do Gaussian conditioning.
    """
    x_total = np.concatenate([x_cond_raw, x_pred_raw]).astype(np.float64)
    order = np.argsort(x_total)
    x_sorted = x_total[order]

    n_cond = x_cond_raw.size
    idx_cond_orig = np.arange(n_cond, dtype=int)
    pos_in_sorted = np.empty_like(order)
    pos_in_sorted[order] = np.arange(order.size)
    idx_cond = pos_in_sorted[idx_cond_orig]

    K_rbf = _rbf_kernel(x_sorted, cfg.BASE_RBF_VAR, cfg.BASE_RBF_ELL)
    # K_obs_total corresponds to x_total in ORIGINAL order; we must reorder it to sorted order
    K_noise_sorted = K_obs_total[np.ix_(order, order)]
    Sigma_total = K_rbf + K_noise_sorted
    Sigma_total = 0.5 * (Sigma_total + Sigma_total.T)

    mu_total = np.zeros_like(x_sorted)
    idx_pred, mu_post, Sigma_post = gaussian_condition(
        mu_total=mu_total,
        Sigma_total=Sigma_total,
        idx_cond=idx_cond,
        y_cond=y_cond,
        jitter=cfg.POST_JITTER
    )
    return x_sorted[idx_pred], mu_post, Sigma_post, x_sorted, Sigma_total, idx_cond, idx_pred

def true_gp_posterior_mean(x_cond_raw: np.ndarray,
                           y_cond: np.ndarray,
                           x_pred_raw: np.ndarray):
    """
    Compute ground-truth posterior mean using the TRUE GP (mean_true, cov_true).
    """
    x_total = np.concatenate([x_cond_raw, x_pred_raw]).astype(np.float64)
    order = np.argsort(x_total)
    x_sorted = x_total[order]

    n_cond = x_cond_raw.size
    idx_cond_orig = np.arange(n_cond, dtype=int)
    pos_in_sorted = np.empty_like(order)
    pos_in_sorted[order] = np.arange(order.size)
    idx_cond = pos_in_sorted[idx_cond_orig]

    mu_total = mean_true(x_sorted)
    K_total = cov_true(x_sorted)

    idx_pred, mu_post, Sigma_post = gaussian_condition(
        mu_total=mu_total,
        Sigma_total=K_total,
        idx_cond=idx_cond,
        y_cond=y_cond,
        jitter=cfg.POST_JITTER
    )
    return x_sorted[idx_pred], mu_post, Sigma_post, x_sorted, mu_total, K_total, idx_cond, idx_pred
