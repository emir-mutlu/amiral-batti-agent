"""Epsilon-greedy action selection over legal shots."""

from __future__ import annotations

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

    legal_actions = action_mask.nonzero(as_tuple=True)[0]
    if legal_actions.numel() == 0:
        raise ValueError("Eylem maskesinde yasal atış yok.")
    if epsilon == 1 or (epsilon > 0 and rng.random() < epsilon):
        return rng.choice(legal_actions.tolist())

    device = next(online_network.parameters()).device
    with torch.no_grad():
        q_values = online_network(state.unsqueeze(0).to(device))[0]
        legal_q = q_values[legal_actions.to(device)]
        if not torch.isfinite(legal_q).all().item():
            raise FloatingPointError("Yasal atışların Q değerleri sonlu olmalıdır.")
        best_legal = legal_q.argmax().item()
    return int(legal_actions[best_legal].item())
