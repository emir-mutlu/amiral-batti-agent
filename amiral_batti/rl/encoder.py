"""Açık oyun gözlemini CPU tensörlerine dönüştürür."""

from __future__ import annotations

import torch

from ..board import all_cells
from ..observation import CellState, Observation
from .environment import cell_to_action

CELL_CHANNELS = {
    CellState.UNKNOWN: 0,
    CellState.MISS: 1,
    CellState.HIT: 2,
    CellState.SUNK: 3,
}


def encode_observation(observation: Observation) -> tuple[torch.Tensor, torch.Tensor]:
    """Dört hücre kanalı, kalan filo sayıları ve yasal atış maskesini döndür."""
    size = observation.size
    num_cells = size * size
    fleet_offset = len(CELL_CHANNELS) * num_cells
    features = [0.0] * (fleet_offset + size)
    mask = [False] * num_cells
    can_shoot = not observation.done

    for cell in all_cells(size):
        action = cell_to_action(cell, size)
        channel = CELL_CHANNELS[observation.state_of(cell)]
        features[channel * num_cells + action] = 1.0
        mask[action] = can_shoot and cell not in observation.shot_cells

    for length in observation.remaining_ship_lengths:
        features[fleet_offset + length - 1] += 1.0

    return (
        torch.tensor(features, dtype=torch.float32, device="cpu"),
        torch.tensor(mask, dtype=torch.bool, device="cpu"),
    )
