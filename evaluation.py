import numpy as np

def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))

def sse(a: np.ndarray, b: np.ndarray) -> float:
    d = a - b
    return float(np.sum(d * d))

def coverage(y_true: np.ndarray, mu: np.ndarray, var: np.ndarray, z: float) -> float:
    sd = np.sqrt(np.clip(var, 0.0, np.inf))
    lo = mu - z * sd
    hi = mu + z * sd
    return float(np.mean((y_true >= lo) & (y_true <= hi)))
