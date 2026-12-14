"""A fully connected network that predicts one Q value per shot index."""

from __future__ import annotations

import torch
from torch import nn

DEFAULT_HIDDEN_SIZES = (64, 64)


def normalize_hidden_sizes(sizes: tuple[int, int] | list[int]) -> tuple[int, int]:
    """Validate the two hidden widths and make the configuration immutable."""
    if (not isinstance(sizes, (list, tuple)) or len(sizes) != 2
            or any(type(size) is not int or size <= 0 for size in sizes)):
        raise ValueError("hidden_sizes iki pozitif tam sayı içermelidir.")
    return sizes[0], sizes[1]


def count_parameters(input_dim: int, num_actions: int, hidden_sizes: tuple[int, int]) -> int:
    """Count the weights and biases without allocating the network."""
    first, second = normalize_hidden_sizes(hidden_sizes)
    return (input_dim + 1) * first + (first + 1) * second + (second + 1) * num_actions


class QNetwork(nn.Module):
    """Predict action values from FP32 features for a fixed board size."""

    def __init__(self, input_dim: int, num_actions: int, hidden_sizes: tuple[int, int] | list[int] = DEFAULT_HIDDEN_SIZES):
        super().__init__()
        if type(input_dim) is not int or input_dim <= 0:
            raise ValueError("Girdi boyutu pozitif bir tam sayı olmalıdır.")
        if type(num_actions) is not int or num_actions <= 0:
            raise ValueError("Eylem sayısı pozitif bir tam sayı olmalıdır.")
        self.input_dim = input_dim
        self.num_actions = num_actions
        self.hidden_sizes = normalize_hidden_sizes(hidden_sizes)
        first, second = self.hidden_sizes
        self.layers = nn.Sequential(
            nn.Linear(input_dim, first, device="cpu", dtype=torch.float32),
            nn.ReLU(),
            nn.Linear(first, second, device="cpu", dtype=torch.float32),
            nn.ReLU(),
            nn.Linear(second, num_actions, device="cpu", dtype=torch.float32),
        )

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        if states.ndim != 2 or states.shape[1] != self.input_dim:
            raise ValueError(f"Girdi şekli [B, {self.input_dim}] olmalıdır.")
        if states.dtype != torch.float32:
            raise TypeError("Girdi tensörü torch.float32 olmalıdır.")
        return self.layers(states)
