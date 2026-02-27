import numpy as np

def empirical_mean_cov(Y: np.ndarray):
    """
    Y: (N, R) repeated samples.
    Returns:
      mu_obs: (N,)
      K_obs: (N,N) unbiased sample covariance.
    """
    Y = np.asarray(Y, dtype=np.float64)
    mu = Y.mean(axis=1)
    Yc = Y - mu[:, None]
    R = Y.shape[1]
    K = (Yc @ Yc.T) / max(R - 1, 1)
    K = 0.5 * (K + K.T)
    return mu, K
