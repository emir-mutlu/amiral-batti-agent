"""Expose a trained Q-network through the classic Agent interface."""

from ..board import Cell
from ..observation import Observation
from ..rl.encoder import encode_observation
from ..rl.environment import action_to_cell
from ..rl.network import QNetwork
from ..rl.policy import select_action
from .base import Agent


class MaskedDQNAgent(Agent):
    name = "masked_dqn"

    def __init__(self, model: QNetwork):
        super().__init__(seed=0)
        self.model = model

    def select_shot(self, observation: Observation) -> Cell:
        features, mask = encode_observation(observation)
        action = select_action(self.model, features, mask, epsilon=0.0, rng=self.rng)
        return action_to_cell(action, observation.size)
