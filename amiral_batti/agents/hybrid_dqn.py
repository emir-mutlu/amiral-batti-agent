"""Expose a CSP-augmented Q-network through the classic Agent interface."""

from pathlib import Path

import torch

from ..board import Cell
from ..observation import Observation
from ..rl.checkpoint import DQNModelBundle, load_model_bundle
from ..rl.csp_features import HybridObservationEncoder
from ..rl.encoder import HYBRID_ENCODER, feature_dimensions
from .dqn import MaskedDQNAgent


class HybridDQNAgent(MaskedDQNAgent):
    name = "hybrid_dqn"

    def __init__(self, bundle: DQNModelBundle, *, capture_decisions: bool = False):
        if bundle.encoder != HYBRID_ENCODER:
            raise ValueError("HybridDQNAgent için hibrit checkpoint gerekir.")
        if (bundle.model.input_dim, bundle.model.num_actions) != feature_dimensions(bundle.board_size, bundle.encoder):
            raise ValueError("Hibrit model boyutları encoder ile eşleşmiyor.")
        super().__init__(bundle.model, capture_decisions=capture_decisions)
        self.encoder = HybridObservationEncoder()

    @classmethod
    def from_checkpoint(cls, path: Path, *, device: str | torch.device = "cpu") -> "HybridDQNAgent":
        return cls(load_model_bundle(path, device=device))

    def select_shot(self, observation: Observation) -> Cell:
        if observation.size ** 2 != self.model.num_actions:
            raise ValueError("Gözlem boyutu hibrit modelle eşleşmiyor.")
        features, mask, method = self.encoder.encode_with_method(observation)
        return self._choose_shot(observation, features, mask, method)
