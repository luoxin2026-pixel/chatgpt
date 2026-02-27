import math
import torch
import torch.nn as nn
import synthetic_config as cfg

class MeanNet(nn.Module):
    def __init__(self, hidden: int, layers: int):
        super().__init__()
        layers = max(2, layers)
        mods = [nn.Linear(1, hidden), nn.ReLU()]
        for _ in range(layers - 2):
            mods += [nn.Linear(hidden, hidden), nn.ReLU()]
        mods += [nn.Linear(hidden, 1)]
        self.net = nn.Sequential(*mods)

    def forward(self, x):
        # x: (B,1)
        return self.net(x)

class CovNet(nn.Module):
    def __init__(self, input_size: int, hidden: int, layers: int, diag_eps: float):
        super().__init__()
        self.input_size = int(input_size)
        self.diag_eps = float(diag_eps)
        tri = self.input_size * (self.input_size + 1) // 2
        layers = max(2, layers)

        mods = [nn.Linear(self.input_size, hidden), nn.ReLU()]
        for _ in range(layers - 2):
            mods += [nn.Linear(hidden, hidden), nn.ReLU()]
        mods += [nn.Linear(hidden, tri)]
        self.net = nn.Sequential(*mods)

        # Scaling matrix S_ij = sqrt(1/(i+j+1))
        S = torch.zeros((self.input_size, self.input_size), dtype=torch.float32)
        for i in range(self.input_size):
            for j in range(self.input_size):
                S[i, j] = math.sqrt(1.0 / (i + j + 1.0))
        self.register_buffer("S", S)

        tril_i, tril_j = torch.tril_indices(row=self.input_size, col=self.input_size, offset=0)
        self.register_buffer("tril_i", tril_i)
        self.register_buffer("tril_j", tril_j)

    def forward(self, x):
        # x: (B, input_size)
        B = x.shape[0]
        v = self.net(x)  # (B, tri)
        L = torch.zeros((B, self.input_size, self.input_size), dtype=v.dtype, device=v.device)
        L[:, self.tril_i, self.tril_j] = v
        K = L @ L.transpose(1, 2)      # PSD
        K = K * self.S                  # Hadamard scaling (keep PSD if S PSD)
        # add tiny diagonal epsilon to avoid singular matrices
        eye = torch.eye(self.input_size, dtype=K.dtype, device=K.device).unsqueeze(0)
        K = K + (self.diag_eps * eye)
        # symmetrize
        K = 0.5 * (K + K.transpose(1, 2))
        return K
