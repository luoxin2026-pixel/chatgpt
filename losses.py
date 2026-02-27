import torch
import synthetic_config as cfg

def mse_loss(pred, target):
    return torch.mean((pred - target) ** 2)

def _safe_cholesky(A: torch.Tensor, jitter: float, jitter_max: float, grow: float):
    """
    Try Cholesky with increasing jitter. Returns (L, used_jitter, ok).
    A: (B,n,n)
    """
    B, n, _ = A.shape
    eye = torch.eye(n, device=A.device, dtype=A.dtype).unsqueeze(0)
    j = float(jitter)
    while j <= jitter_max:
        Aj = A + j * eye
        L, info = torch.linalg.cholesky_ex(Aj)
        if torch.all(info == 0):
            return L, j, True
        j *= grow
    # last attempt
    Aj = A + jitter_max * eye
    L, info = torch.linalg.cholesky_ex(Aj)
    ok = bool(torch.all(info == 0))
    return L, jitter_max, ok

def logdet_divergence(K_pred: torch.Tensor, K_obs: torch.Tensor,
                      jitter: float = None):
    """
    LogDet divergence D_LD(K_pred, K_obs) = tr(K_pred^{-1} K_obs) + log|K_pred| - log|K_obs| - n
    Implemented stably via Cholesky and cholesky_solve.
    K_pred, K_obs: (B,n,n)
    """
    if jitter is None:
        jitter = cfg.LOSS_JITTER

    # ensure symmetry
    Kp = 0.5 * (K_pred + K_pred.transpose(1,2))
    Ko = 0.5 * (K_obs + K_obs.transpose(1,2))

    Lp, jp, okp = _safe_cholesky(Kp, jitter, cfg.LOSS_JITTER_MAX, cfg.LOSS_JITTER_GROW)
    Lo, jo, oko = _safe_cholesky(Ko, jitter, cfg.LOSS_JITTER_MAX, cfg.LOSS_JITTER_GROW)

    B, n, _ = Kp.shape

    # If any fails, return a finite penalty for those batches (avoid NaN)
    penalty = torch.full((B,), 1e6, device=Kp.device, dtype=Kp.dtype)
    ok_mask = torch.ones((B,), device=Kp.device, dtype=torch.bool)

    if not okp:
        # if global fail (rare), fall back to penalty
        return torch.mean(penalty)
    if not oko:
        return torch.mean(penalty)

    # tr(Kp^{-1} Ko)
    X = torch.cholesky_solve(Ko, Lp)  # solves Kp * X = Ko
    tr_term = torch.diagonal(X, dim1=1, dim2=2).sum(dim=1)

    # logdet via cholesky diagonals
    logdet_p = 2.0 * torch.log(torch.diagonal(Lp, dim1=1, dim2=2)).sum(dim=1)
    logdet_o = 2.0 * torch.log(torch.diagonal(Lo, dim1=1, dim2=2)).sum(dim=1)

    d = tr_term + logdet_p - logdet_o - float(n)
    # average over batch
    return torch.mean(d)
