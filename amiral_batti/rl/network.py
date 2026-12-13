"""A fully connected network that predicts one Q value per shot index."""

from __future__ import annotations

import torch
from torch import nn


class QNetwork(nn.Module):
    """Predict action values from FP32 features for a fixed board size."""

    def __init__(self, input_dim: int, num_actions: int):
        super().__init__()
        if type(input_dim) is not int or input_dim <= 0:
            raise ValueError("Girdi boyutu pozitif bir tam sayı olmalıdır.")
        if type(num_actions) is not int or num_actions <= 0:
            raise ValueError("Eylem sayısı pozitif bir tam sayı olmalıdır.")
        self.input_dim = input_dim
        self.num_actions = num_actions
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 64, device="cpu", dtype=torch.float32),
            nn.ReLU(),
            nn.Linear(64, 64, device="cpu", dtype=torch.float32),
            nn.ReLU(),
            nn.Linear(64, num_actions, device="cpu", dtype=torch.float32),
        )

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        if states.ndim != 2 or states.shape[1] != self.input_dim:
            raise ValueError(f"Girdi şekli [B, {self.input_dim}] olmalıdır.")
        if states.dtype != torch.float32:
            raise TypeError("Girdi tensörü torch.float32 olmalıdır.")
        return self.layers(states)
