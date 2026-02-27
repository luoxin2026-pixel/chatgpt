import numpy as np
import synthetic_config as cfg

def _linspace_unique(a: float, b: float, n: int) -> np.ndarray:
    if n <= 0:
        return np.empty((0,), dtype=np.float64)
    x = np.linspace(a, b, n, dtype=np.float64)
    x = np.unique(x)
    if x.size < n:
        x = np.linspace(a, b, n, dtype=np.float64)
        eps = np.finfo(np.float64).eps
        x[1:-1] += eps * np.arange(1, n-1)
    return x

def make_sampling_points() -> np.ndarray:
    """
    Piecewise non-uniform sampling:
      - low-x: very dense
      - mid: moderate
      - high-x: extremely sparse (only a handful of points)
    Returns sorted x of length cfg.N_ALL.
    """
    x1 = _linspace_unique(cfg.DENSE_RANGE[0], cfg.DENSE_RANGE[1], cfg.N_DENSE)
    x2 = _linspace_unique(cfg.MID_RANGE[0],   cfg.MID_RANGE[1],   cfg.N_MID)
    x3 = _linspace_unique(cfg.SPARSE_RANGE[0],cfg.SPARSE_RANGE[1],cfg.N_SPARSE)
    x = np.concatenate([x1, x2, x3]).astype(np.float64)
    x = np.sort(x)
    assert x.size == cfg.N_ALL, f"Expected {cfg.N_ALL} points, got {x.size}"
    return x
