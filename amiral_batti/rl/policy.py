"""Epsilon-greedy action selection over legal shots."""

from __future__ import annotations

from math import isfinite
from numbers import Real
from random import Random

import torch

from .network import QNetwork


def select_action(
    online_network: QNetwork,
    state: torch.Tensor,
    action_mask: torch.Tensor,
    *,
    epsilon: float,
    rng: Random,
) -> int:
    """Select a shot index from the encoder's CPU outputs."""
    if isinstance(epsilon, bool) or not isinstance(epsilon, Real) or not 0 <= epsilon <= 1:
        raise ValueError("epsilon 0 ile 1 arasında bir sayı olmalıdır.")
    if (state.shape != (online_network.input_dim,) or state.dtype != torch.float32
            or state.device.type != "cpu"):
        raise ValueError("Gözlem özellikleri CPU üzerinde float32 [D] olmalıdır.")
    if (action_mask.shape != (online_network.num_actions,) or action_mask.dtype != torch.bool
            or action_mask.device.type != "cpu"):
        raise ValueError("Eylem maskesi CPU üzerinde bool [A] olmalıdır.")

    legal_actions = action_mask.nonzero(as_tuple=True)[0].tolist()
    if not legal_actions:
        raise ValueError("Eylem maskesinde yasal atış yok.")
    if epsilon == 1 or (epsilon > 0 and rng.random() < epsilon):
        return rng.choice(legal_actions)

    device = next(online_network.parameters()).device
    with torch.inference_mode():
        # Read the small output vector once. The mask and game stay on the CPU.
        q_values = online_network(state.unsqueeze(0).to(device))[0].tolist()
    if not all(isfinite(q_values[action]) for action in legal_actions):
        raise FloatingPointError("Yasal atışların Q değerleri sonlu olmalıdır.")
    # Both nonzero and max preserve the first legal index on ties.
    return max(legal_actions, key=q_values.__getitem__)
