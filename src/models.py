"""MLP PyTorch avec prétraitement intégré (signed-log1p + standardisation) => l'ONNX exporté
accepte directement les features brutes. `Dense` utilise x @ W + b (MatMul) pour permettre
la quantification dynamique int8 d'ONNX Runtime (nn.Linear s'exporte en Gemm, non quantifié)."""
import numpy as np
import torch
import torch.nn as nn


def signed_log1p_np(x):
    return np.sign(x) * np.log1p(np.abs(x))


class Dense(nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n_in, n_out) * (2.0 / n_in) ** 0.5)
        self.bias = nn.Parameter(torch.zeros(n_out))

    def forward(self, x):
        return x @ self.weight + self.bias


class IoTMLP(nn.Module):
    def __init__(self, n_features, n_classes, hidden=(128, 64), dropout=0.1):
        super().__init__()
        self.register_buffer("mean", torch.zeros(n_features))
        self.register_buffer("std", torch.ones(n_features))
        layers, d = [], n_features
        for h in hidden:
            layers += [Dense(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(Dense(d, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        x = torch.sign(x) * torch.log1p(torch.abs(x))
        return self.net((x - self.mean) / self.std)


class WithSoftmax(nn.Module):
    """Wrapper d'export : sortie = probabilités."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return torch.softmax(self.model(x), dim=1)
