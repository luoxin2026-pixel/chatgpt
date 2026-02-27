import os
import numpy as np
import synthetic_config as cfg

def split_every_k(X: np.ndarray, mu_obs: np.ndarray, K_obs: np.ndarray, stride: int):
    n = X.size
    cond_idx = np.arange(0, n, stride, dtype=int)
    mask = np.ones(n, dtype=bool)
    mask[cond_idx] = False
    train_idx = np.nonzero(mask)[0]

    X_cond = X[cond_idx]
    X_train = X[train_idx]
    mu_cond = mu_obs[cond_idx]
    mu_train = mu_obs[train_idx]

    K_cond = K_obs[np.ix_(cond_idx, cond_idx)]
    K_train = K_obs[np.ix_(train_idx, train_idx)]

    return (cond_idx, train_idx,
            X_cond, mu_cond, K_cond,
            X_train, mu_train, K_train)

def build_cov_blocks(X_train: np.ndarray, K_train: np.ndarray,
                     block_size: int, n_blocks: int, seed: int):
    """
    Randomly cut many (block_size x block_size) sub-covariances.
    Each sample:
      input: x_block (block_size,)
      label: K_block (block_size, block_size)
    Indices are sorted to preserve order.
    """
    rng = np.random.default_rng(seed)
    n = X_train.size
    if block_size > n:
        raise ValueError(f"block_size={block_size} > training size={n}")

    Xb = np.empty((n_blocks, block_size), dtype=np.float32)
    Kb = np.empty((n_blocks, block_size, block_size), dtype=np.float32)
    Ib = np.empty((n_blocks, block_size), dtype=np.int32)

    for i in range(n_blocks):
        idx = rng.choice(n, size=block_size, replace=False)
        idx.sort()
        Ib[i] = idx
        Xb[i] = X_train[idx].astype(np.float32)
        blk = K_train[np.ix_(idx, idx)]
        blk = 0.5 * (blk + blk.T)
        Kb[i] = blk.astype(np.float32)

    return Xb, Kb, Ib

def train_val_split_blocks(Xb: np.ndarray, Kb: np.ndarray, frac: float, seed: int):
    rng = np.random.default_rng(seed)
    n = Xb.shape[0]
    perm = rng.permutation(n)
    n_train = int(frac * n)
    tr = perm[:n_train]
    va = perm[n_train:]
    return (Xb[tr], Kb[tr]), (Xb[va], Kb[va])

def zscore_params(x: np.ndarray):
    m = float(np.mean(x))
    s = float(np.std(x)) if float(np.std(x)) > 0 else 1.0
    return m, s

def zscore_apply(x: np.ndarray, m: float, s: float):
    return (x - m) / s

def save_artifacts(payload: dict, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(out_dir, "artifacts.npz"), **payload)
