import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import synthetic_config as cfg
from losses import mse_loss, logdet_divergence

class MeanDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray, x_mean: float, x_std: float):
        self.x = ((x - x_mean) / x_std).astype(np.float32)
        self.y = y.astype(np.float32)

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, idx):
        return self.x[idx:idx+1], self.y[idx:idx+1]

class CovDataset(Dataset):
    def __init__(self, x_blocks: np.ndarray, k_blocks: np.ndarray, x_mean: float, x_std: float):
        self.x = ((x_blocks - x_mean) / x_std).astype(np.float32)  # (B,100)
        self.k = k_blocks.astype(np.float32)                       # (B,100,100)

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, idx):
        return self.x[idx], self.k[idx]

def train_mean_net(model, train_ds, val_ds, device: str):
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.MEAN_LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=20)

    best = float("inf")
    best_state = None
    bad = 0

    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False, drop_last=False)

    for epoch in range(cfg.MEAN_EPOCHS):
        model.train()
        tl = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            pred = model(xb)
            loss = mse_loss(pred, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tl += float(loss.detach().cpu()) * xb.shape[0]
        tl /= len(train_ds)

        model.eval()
        vl = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                pred = model(xb)
                loss = mse_loss(pred, yb)
                vl += float(loss.detach().cpu()) * xb.shape[0]
        vl /= len(val_ds)

        scheduler.step(vl)

        if (epoch % 50) == 0 or epoch == cfg.MEAN_EPOCHS - 1:
            lr = opt.param_groups[0]["lr"]
            print(f"[MeanNet] epoch={epoch:4d} train={tl:.6g} val={vl:.6g} lr={lr:.2g}")

        if vl + 1e-12 < best:
            best = vl
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= cfg.MEAN_PATIENCE:
                print(f"[MeanNet] early stop at epoch {epoch}, best val={best:.6g}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best

def train_cov_net(model, train_ds, val_ds, device: str):
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.COV_LR, weight_decay=cfg.COV_WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=25)

    best = float("inf")
    best_state = None
    bad = 0

    train_loader = DataLoader(train_ds, batch_size=24, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=24, shuffle=False, drop_last=False)

    for epoch in range(cfg.COV_EPOCHS):
        model.train()
        tl = 0.0
        nb = 0
        for xb, kb in train_loader:
            xb = xb.to(device)
            kb = kb.to(device)
            Kp = model(xb)
            loss = logdet_divergence(Kp, kb)
            if not torch.isfinite(loss):
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.COV_GRAD_CLIP)
            opt.step()
            tl += float(loss.detach().cpu())
            nb += 1
        tl = tl / max(nb, 1)

        model.eval()
        vl = 0.0
        nbv = 0
        with torch.no_grad():
            for xb, kb in val_loader:
                xb = xb.to(device)
                kb = kb.to(device)
                Kp = model(xb)
                loss = logdet_divergence(Kp, kb)
                if not torch.isfinite(loss):
                    continue
                vl += float(loss.detach().cpu())
                nbv += 1
        vl = vl / max(nbv, 1)
        scheduler.step(vl)

        if (epoch % 50) == 0 or epoch == cfg.COV_EPOCHS - 1:
            lr = opt.param_groups[0]["lr"]
            print(f"[CovNet ] epoch={epoch:4d} train={tl:.6g} val={vl:.6g} lr={lr:.2g} nb={nb}")

        if vl + 1e-12 < best:
            best = vl
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= cfg.COV_PATIENCE:
                print(f"[CovNet ] early stop at epoch {epoch}, best val={best:.6g}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best
