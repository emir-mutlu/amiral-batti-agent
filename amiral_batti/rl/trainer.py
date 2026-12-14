"""Run one DQN optimizer step using masked Bellman targets."""

from __future__ import annotations

from copy import deepcopy
from math import isfinite
from numbers import Real

import torch
from torch import nn

from .device import resolve_device
from .network import QNetwork
from .replay_buffer import Batch


def _validate_gamma(gamma: float) -> None:
    if isinstance(gamma, bool) or not isinstance(gamma, Real) or not 0 <= gamma <= 1:
        raise ValueError("gamma 0 ile 1 arasında bir sayı olmalıdır.")


@torch.no_grad()
def compute_bellman_targets(target_network: nn.Module, batch: Batch, gamma: float) -> torch.Tensor:
    """Use the reward for terminal rows and bootstrap from legal actions otherwise."""
    _validate_gamma(gamma)
    targets = batch.rewards.clone()
    continuing = ~batch.terminated
    masks = batch.next_masks[continuing]
    if masks.shape[0] > 0:
        if not masks.any(dim=1).all().item():
            raise ValueError("Terminal olmayan bir satırın sonraki maskesinde yasal atış yok.")
        # Truncated rows retain the final observation from before reset.
        next_q = target_network(batch.next_states[continuing])
        if not torch.isfinite(next_q[masks]).all().item():
            raise FloatingPointError("Yasal sonraki atışların Q değerleri sonlu olmalıdır.")
        next_best = next_q.masked_fill(~masks, -torch.inf).amax(dim=1)
        targets[continuing] += gamma * next_best

    if not torch.isfinite(targets).all().item():
        raise FloatingPointError("Bellman hedefleri sonlu olmalıdır.")
    return targets


class DQNTrainer:
    """Update the online network and sync the target after successful steps."""

    def __init__(
        self,
        online_network: QNetwork,
        *,
        device: str | torch.device = "cpu",
        gamma: float = 1.0,
        learning_rate: float = 1e-3,
        target_sync_interval: int = 100,
        max_grad_norm: float | None = None,
    ):
        _validate_gamma(gamma)
        if (isinstance(learning_rate, bool) or not isinstance(learning_rate, Real)
                or not isfinite(learning_rate) or learning_rate <= 0):
            raise ValueError("Öğrenme oranı pozitif ve sonlu olmalıdır.")
        if type(target_sync_interval) is not int or target_sync_interval <= 0:
            raise ValueError("Hedef ağ eşitleme aralığı pozitif bir tam sayı olmalıdır.")
        if max_grad_norm is not None and (
            isinstance(max_grad_norm, bool) or not isinstance(max_grad_norm, Real)
            or not isfinite(max_grad_norm) or max_grad_norm <= 0
        ):
            raise ValueError("max_grad_norm pozitif ve sonlu olmalıdır.")

        self.device = resolve_device(device) if isinstance(device, str) else device
        self.gamma = gamma
        self.target_sync_interval = target_sync_interval
        self.max_grad_norm = max_grad_norm
        self.update_count = 0
        self.online_network = online_network.to(self.device)
        self.target_network = deepcopy(self.online_network)
        self.target_network.requires_grad_(False)
        self.target_network.eval()
        self.optimizer = torch.optim.Adam(self.online_network.parameters(), lr=learning_rate)
        self.loss_fn = nn.SmoothL1Loss()

    def sync_target(self) -> None:
        """Copy the online weights into the target network's independent storage."""
        self.target_network.load_state_dict(self.online_network.state_dict())

    def train_step(self, batch: Batch) -> float:
        """Update the online network from one sampled batch and return the loss."""
        num_actions = self.online_network.num_actions
        if batch.states.shape[0] == 0 or batch.states.shape[1] != self.online_network.input_dim:
            raise ValueError("Batch boş olamaz ve özellik boyutu ağla eşleşmelidir.")
        if batch.next_masks.shape[1] != num_actions:
            raise ValueError("Sonraki maskelerin genişliği ağın eylem sayısıyla eşleşmelidir.")
        if ((batch.actions < 0) | (batch.actions >= num_actions)).any().item():
            raise ValueError("Batch eylemleri ağın eylem aralığında olmalıdır.")

        batch = batch.to(self.device)
        self.online_network.train()
        self.optimizer.zero_grad(set_to_none=True)
        targets = compute_bellman_targets(self.target_network, batch, self.gamma)
        q_values = self.online_network(batch.states)
        selected_q = q_values.gather(1, batch.actions.unsqueeze(1)).squeeze(1)
        loss = self.loss_fn(selected_q, targets)
        if not torch.isfinite(loss).item():
            raise FloatingPointError("DQN kaybı sonlu olmalıdır.")

        loss.backward()
        finite_grads = [
            torch.isfinite(parameter.grad).all()
            for parameter in self.online_network.parameters()
            if parameter.grad is not None
        ]
        if not torch.stack(finite_grads).all().item():
            self.optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError("Online ağ gradyanları sonlu olmalıdır.")
        if self.max_grad_norm is not None:
            nn.utils.clip_grad_norm_(self.online_network.parameters(), self.max_grad_norm, error_if_nonfinite=True)
        self.optimizer.step()
        self.update_count += 1
        if self.update_count % self.target_sync_interval == 0:
            self.sync_target()
        return float(loss.item())
