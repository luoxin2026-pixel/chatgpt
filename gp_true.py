import numpy as np
import synthetic_config as cfg

def mean_true(x: np.ndarray) -> np.ndarray:
    """
    True mean: monotone, near-linear at low x, rapid growth at high x.
    mu(x) = d + a*x + b*(exp(c*x)-1)
    For small x: exp(c*x)-1 ~ c*x => mu ~ d + (a + b*c)*x.
    """
    x = np.asarray(x, dtype=np.float64)
    return cfg.MU_D + cfg.MU_A * x + cfg.MU_B * (np.exp(cfg.MU_C * x) - 1.0)

def _rbf(x: np.ndarray, var: float, ell: float) -> np.ndarray:
    x = x.reshape(-1, 1)
    d2 = (x - x.T) ** 2
    return var * np.exp(-0.5 * d2 / (ell ** 2))

def _matern32(x: np.ndarray, var: float, ell: float) -> np.ndarray:
    x = x.reshape(-1, 1)
    r = np.abs(x - x.T)
    s = np.sqrt(3.0) * r / ell
    return var * (1.0 + s) * np.exp(-s)

def _periodic(x: np.ndarray, var: float, ell: float, p: float) -> np.ndarray:
    x = x.reshape(-1, 1)
    sin2 = np.sin(np.pi * np.abs(x - x.T) / p) ** 2
    return var * np.exp(-2.0 * sin2 / (ell ** 2))

def cov_true(x: np.ndarray) -> np.ndarray:
    """Complex-but-stable PSD covariance: RBF + Matern32 + Periodic."""
    K = (_rbf(x, cfg.RBF_VAR, cfg.RBF_ELL)
         + _matern32(x, cfg.MAT32_VAR, cfg.MAT32_ELL)
         + _periodic(x, cfg.PER_VAR, cfg.PER_ELL, cfg.PER_P))
    K = K + cfg.K_JITTER * np.eye(K.shape[0], dtype=np.float64)
    return K

def sample_gp(x: np.ndarray, n_draws: int, seed: int = None) -> np.ndarray:
    """
    Draw n_draws samples from the true GP at inputs x.
    Returns Y with shape (N, n_draws).
    """
    rng = np.random.default_rng(cfg.SEED if seed is None else seed)
    mu = mean_true(x)
    K = cov_true(x)
    L = np.linalg.cholesky(K)
    Z = rng.standard_normal(size=(x.size, n_draws), dtype=np.float64)
    Y = mu[:, None] + L @ Z
    return Y
