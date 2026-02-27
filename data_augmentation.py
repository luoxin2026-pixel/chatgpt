import numpy as np

def augment_high_x(X: np.ndarray,
                   y: np.ndarray,
                   y_sigma: np.ndarray,
                   high_count: int,
                   multiplier: int,
                   seed: int):
    """
    Choose the top 'high_count' x points and generate 'multiplier' synthetic y's per point:
      y_aug ~ Normal(y_i, y_sigma_i)
    Returns augmented arrays (X_aug, y_aug).
    """
    if high_count <= 0 or multiplier <= 0:
        return X, y

    rng = np.random.default_rng(seed)
    n = X.size
    high_count = min(high_count, n)
    idx = np.argsort(X)[-high_count:]  # highest x
    X_high = X[idx]
    y_high = y[idx]
    s_high = y_sigma[idx]

    # Repeat x
    X_rep = np.repeat(X_high, multiplier)
    # Sample y
    y_rep = rng.normal(loc=np.repeat(y_high, multiplier),
                       scale=np.repeat(s_high, multiplier))

    X_aug = np.concatenate([X, X_rep]).astype(np.float64)
    y_aug = np.concatenate([y, y_rep]).astype(np.float64)
    return X_aug, y_aug
