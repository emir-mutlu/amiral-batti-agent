"""Expose a trained Q-network through the classic Agent interface."""

from dataclasses import dataclass

import torch

from ..board import Cell
from ..observation import Observation
from ..rl.encoder import encode_observation
from ..rl.environment import action_to_cell
from ..rl.network import QNetwork
from ..rl.policy import select_action
from .base import Agent


@dataclass(frozen=True)
class ShotDecision:
    size: int
    step: int
    action: int
    legal: tuple[bool, ...]
    q_values: tuple[float, ...]
    csp_method: str | None
    csp_values: tuple[float, ...] | None


class MaskedDQNAgent(Agent):
    name = "masked_dqn"

    def __init__(self, model: QNetwork, *, capture_decisions: bool = False):
        super().__init__(seed=0)
        self.model = model
        self.capture_decisions = capture_decisions
        self.last_decision: ShotDecision | None = None

    def reset(self, observation: Observation, seed: int | str | None = None) -> None:
        super().reset(observation, seed)
        self.last_decision = None

    def select_shot(self, observation: Observation) -> Cell:
        features, mask = encode_observation(observation)
        return self._choose_shot(observation, features, mask)

    def _choose_shot(self, observation: Observation, features: torch.Tensor, mask: torch.Tensor,
                     csp_method: str | None = None) -> Cell:
        scores: list[float] = []
        action = select_action(self.model, features, mask, epsilon=0.0, rng=self.rng,
                               on_scores=scores.extend if self.capture_decisions else None)
        if self.capture_decisions:
            self.last_decision = ShotDecision(
                size=observation.size, step=observation.num_shots + 1, action=action,
                legal=tuple(mask.tolist()), q_values=tuple(scores), csp_method=csp_method,
                csp_values=tuple(features[-mask.numel():].tolist()) if csp_method is not None else None,
            )
        return action_to_cell(action, observation.size)
