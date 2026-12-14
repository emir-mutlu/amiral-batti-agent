"""Açık oyun gözlemini CPU tensörlerine dönüştürür."""

from __future__ import annotations

from array import array
from functools import lru_cache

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


@lru_cache(maxsize=32)
def _empty_board(size: int, ship_lengths: tuple[int, ...]):
    """Cache only public board geometry and the initial fleet counts."""
    actions = {cell: cell_to_action(cell, size) for cell in all_cells(size)}
    num_cells = size * size
    fleet_offset = len(CELL_CHANNELS) * num_cells
    features = array("f", [0.0]) * (fleet_offset + size)
    features[:num_cells] = array("f", [1.0]) * num_cells
    for length in ship_lengths:
        features[fleet_offset + length - 1] += 1.0
    return actions, features


def encode_observation(observation: Observation) -> tuple[torch.Tensor, torch.Tensor]:
    """Return independent CPU features and an action mask for a public observation."""
    actions, initial = _empty_board(observation.size, observation.ship_lengths)
    num_cells = len(actions)
    # Each tensor owns a fresh backing buffer. Never expose the cached template.
    features = initial[:]
    mask = bytearray([not observation.done]) * num_cells
    for cell in observation.shot_cells:
        action = actions[cell]
        channel = CELL_CHANNELS[observation.state_of(cell)]
        features[action] = 0.0
        features[channel * num_cells + action] = 1.0
        mask[action] = 0

    fleet_offset = len(CELL_CHANNELS) * num_cells
    for ship in observation.sunk_ships:
        features[fleet_offset + ship.length - 1] -= 1.0

    return torch.frombuffer(features, dtype=torch.float32), torch.frombuffer(mask, dtype=torch.bool)
