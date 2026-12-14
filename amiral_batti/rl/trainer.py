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
def compute_bellman_targets(
    target_network: nn.Module, batch: Batch, gamma: float, *, device: torch.device | None = None,
) -> torch.Tensor:
    """Use the reward for terminal rows and bootstrap from legal actions otherwise."""
    _validate_gamma(gamma)
    device = batch.states.device if device is None else device
    # Filter replay rows on the CPU before transferring data to CUDA. Truncations
    # still bootstrap from the last observation before reset.
    continuing = (~batch.terminated).nonzero(as_tuple=True)[0]
    targets = batch.rewards.to(device, copy=True, non_blocking=device.type == "cuda")
    finite_q = None
    if continuing.numel():
        full = continuing.numel() == batch.terminated.numel()
        masks = batch.next_masks if full else batch.next_masks.index_select(0, continuing)
        if not masks.any(dim=1).all().item():
            raise ValueError("Terminal olmayan bir satırın sonraki maskesinde yasal atış yok.")
        states = batch.next_states if full else batch.next_states.index_select(0, continuing)
        if states.device != device:
            states = states.to(device, non_blocking=device.type == "cuda")
            masks = masks.to(device, non_blocking=device.type == "cuda")
            if not full:
                continuing = continuing.to(device, non_blocking=device.type == "cuda")
        next_q = target_network(states)
        illegal = ~masks
        finite_q = (torch.isfinite(next_q) | illegal).all()
        next_best = next_q.masked_fill(illegal, -torch.inf).amax(dim=1)
        if full:
            targets += gamma * next_best
        else:
            targets[continuing] += gamma * next_best

    finite = torch.isfinite(targets).all()
    if finite_q is not None:
        finite = finite & finite_q
    if not finite.item():
        if finite_q is not None and not finite_q.item():
            raise FloatingPointError("Yasal sonraki atışların Q değerleri sonlu olmalıdır.")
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

        if not self.online_network.training:
            self.online_network.train()
        self.optimizer.zero_grad(set_to_none=True)
        states, actions = batch.states, batch.actions
        if states.device != self.device:
            states = states.to(self.device, non_blocking=self.device.type == "cuda")
            actions = actions.to(self.device, non_blocking=self.device.type == "cuda")
        targets = compute_bellman_targets(self.target_network, batch, self.gamma, device=self.device)
        q_values = self.online_network(states)
        selected_q = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)
        loss = self.loss_fn(selected_q, targets)
        loss_value = loss.item()
        if not isfinite(loss_value):
            raise FloatingPointError("DQN kaybı sonlu olmalıdır.")

        loss.backward()
        # Both extrema propagate NaNs and together detect either infinity.
        # Reduce before checking instead of creating a full mask per gradient.
        extrema = [
            value
            for parameter in self.online_network.parameters()
            if parameter.grad is not None
            for value in torch.aminmax(parameter.grad)
        ]
        if not torch.isfinite(torch.stack(extrema)).all().item():
            self.optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError("Online ağ gradyanları sonlu olmalıdır.")
        if self.max_grad_norm is not None:
            nn.utils.clip_grad_norm_(self.online_network.parameters(), self.max_grad_norm, error_if_nonfinite=True)
        self.optimizer.step()
        self.update_count += 1
        if self.update_count % self.target_sync_interval == 0:
            self.sync_target()
        return loss_value
