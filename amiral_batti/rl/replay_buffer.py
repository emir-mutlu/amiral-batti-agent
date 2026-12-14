"""Store experience transitions in fixed-capacity CPU tensors."""

from __future__ import annotations

from array import array
from dataclasses import InitVar, dataclass
from random import Random

import torch


def _require_cpu_tensor(value: torch.Tensor, shape: tuple[int, ...], dtype: torch.dtype, name: str) -> None:
    if (not isinstance(value, torch.Tensor) or value.shape != shape or value.dtype != dtype
            or value.device.type != "cpu" or value.layout != torch.strided):
        raise ValueError(f"{name} CPU üzerinde {dtype} tipinde ve {shape} şeklinde olmalıdır.")


@dataclass(frozen=True)
class Transition:
    """A public record of the observations and outcome of one shot."""

    state: torch.Tensor
    action: int
    reward: float
    next_state: torch.Tensor
    terminated: bool
    truncated: bool
    next_mask: torch.Tensor
    action_mask: InitVar[torch.Tensor]

    def __post_init__(self, action_mask: torch.Tensor) -> None:
        if not isinstance(action_mask, torch.Tensor) or action_mask.ndim != 1:
            raise ValueError("Güncel eylem maskesi bir boyutlu bir tensör olmalıdır.")
        mask_shape = (action_mask.numel(),)
        _require_cpu_tensor(action_mask, mask_shape, torch.bool, "action_mask")
        _require_cpu_tensor(self.next_mask, mask_shape, torch.bool, "next_mask")
        if type(self.action) is not int or not 0 <= self.action < mask_shape[0]:
            raise ValueError("Eylem maske aralığında bir Python int olmalıdır.")
        if not action_mask[self.action].item():
            raise ValueError("Seçilen eylem güncel maskede yasal olmalıdır.")
        limit = torch.finfo(torch.float32).max
        if type(self.reward) is not float or not -limit <= self.reward <= limit:
            raise ValueError("Ödül float32 aralığında sonlu bir Python float olmalıdır.")
        if type(self.terminated) is not bool or type(self.truncated) is not bool:
            raise ValueError("Bitiş bayrakları bool olmalıdır.")


@dataclass(frozen=True)
class Batch:
    """A batch of transitions with all tensors on the same device."""

    states: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    next_states: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    next_masks: torch.Tensor

    def __post_init__(self) -> None:
        if self.states.ndim != 2 or self.next_masks.ndim != 2:
            raise ValueError("Batch özellikleri [B, D], sonraki maskeler [B, A] olmalıdır.")
        batch_size, input_dim = self.states.shape
        num_actions = self.next_masks.shape[1]
        fields = (
            (self.states, (batch_size, input_dim), torch.float32),
            (self.next_states, (batch_size, input_dim), torch.float32),
            (self.actions, (batch_size,), torch.int64),
            (self.rewards, (batch_size,), torch.float32),
            (self.terminated, (batch_size,), torch.bool),
            (self.truncated, (batch_size,), torch.bool),
            (self.next_masks, (batch_size, num_actions), torch.bool),
        )
        for value, shape, dtype in fields:
            if value.shape != shape or value.dtype != dtype or value.device != self.states.device:
                raise ValueError("Batch tensörlerinin şekli, tipi ve cihazı sözleşmeyle eşleşmelidir.")

    def to(self, device: str | torch.device) -> Batch:
        """Move the batch tensors to a device while preserving their dtypes."""
        if self.states.device == torch.device(device):
            return self
        return Batch(
            states=self.states.to(device),
            actions=self.actions.to(device),
            rewards=self.rewards.to(device),
            next_states=self.next_states.to(device),
            terminated=self.terminated.to(device),
            truncated=self.truncated.to(device),
            next_masks=self.next_masks.to(device),
        )


class ReplayBuffer:
    """Overwrite the oldest transition when full and return independent samples."""

    def __init__(self, capacity: int, input_dim: int, num_actions: int, *, rng: Random):
        if any(type(size) is not int or size <= 0 for size in (capacity, input_dim, num_actions)):
            raise ValueError("Kapasite, girdi boyutu ve eylem sayısı pozitif tam sayılar olmalıdır.")
        self._capacity = capacity
        self._input_dim = input_dim
        self._num_actions = num_actions
        self._rng = rng
        self._size = 0
        self._cursor = 0
        self._states = torch.empty((capacity, input_dim), dtype=torch.float32, device="cpu")
        self._next_states = torch.empty_like(self._states)
        self._next_masks = torch.empty((capacity, num_actions), dtype=torch.bool, device="cpu")
        # Scalar writes and tensor sampling share storage, including after a restore.
        self._action_values = array("q", [0]) * capacity
        self._reward_values = array("f", [0.0]) * capacity
        self._terminated_values = bytearray(capacity)
        self._truncated_values = bytearray(capacity)
        self._actions = torch.frombuffer(self._action_values, dtype=torch.int64)
        self._rewards = torch.frombuffer(self._reward_values, dtype=torch.float32)
        self._terminated = torch.frombuffer(self._terminated_values, dtype=torch.bool)
        self._truncated = torch.frombuffer(self._truncated_values, dtype=torch.bool)

    def __len__(self) -> int:
        return self._size

    def state_dict(self) -> dict:
        """Snapshot occupied physical slots and the sampling stream."""
        return {
            "capacity": self._capacity, "size": self._size, "cursor": self._cursor,
            "input_dim": self._input_dim, "num_actions": self._num_actions,
            "rng": self._rng.getstate(),
            "slots": {name: values[:self._size].clone() for name, values in self._storage().items()},
        }

    def load_state_dict(self, state: dict) -> None:
        """Restore the ring after validating every slot and the RNG state."""
        if (state.get("capacity"), state.get("input_dim"), state.get("num_actions")) != (
            self._capacity, self._input_dim, self._num_actions,
        ):
            raise ValueError("Replay checkpoint boyutları eşleşmiyor.")
        size, cursor = state.get("size"), state.get("cursor")
        if (type(size) is not int or type(cursor) is not int or not 0 <= size <= self._capacity
                or not 0 <= cursor < self._capacity or (size < self._capacity and cursor != size)):
            raise ValueError("Replay checkpoint sayaçları geçersiz.")
        slots = state.get("slots")
        storage = self._storage()
        if not isinstance(slots, dict) or slots.keys() != storage.keys():
            raise ValueError("Replay checkpoint alanları eşleşmiyor.")
        for name, target in storage.items():
            _require_cpu_tensor(slots[name], (size, *target.shape[1:]), target.dtype, name)
        if ((slots["actions"] < 0) | (slots["actions"] >= self._num_actions)).any().item():
            raise ValueError("Replay checkpoint eylemleri geçersiz.")
        rng = Random(0)
        rng.setstate(state["rng"])
        for name, target in storage.items():
            target[:size].copy_(slots[name].detach())
        self._rng.setstate(rng.getstate())
        self._size, self._cursor = size, cursor

    def _storage(self) -> dict[str, torch.Tensor]:
        return {
            "states": self._states, "actions": self._actions, "rewards": self._rewards,
            "next_states": self._next_states, "terminated": self._terminated,
            "truncated": self._truncated, "next_masks": self._next_masks,
        }

    def push(self, transition: Transition) -> None:
        """Copy the tensors into a buffer-owned slot."""
        if not isinstance(transition, Transition):
            raise TypeError("Tampona bir Transition verilmelidir.")
        _require_cpu_tensor(transition.state, (self._input_dim,), torch.float32, "state")
        _require_cpu_tensor(transition.next_state, (self._input_dim,), torch.float32, "next_state")
        _require_cpu_tensor(transition.next_mask, (self._num_actions,), torch.bool, "next_mask")
        if not 0 <= transition.action < self._num_actions:
            raise ValueError("Eylem replay tamponunun aralığında olmalıdır.")

        slot = self._cursor
        self._states[slot].copy_(transition.state.detach())
        self._action_values[slot] = transition.action
        self._reward_values[slot] = transition.reward
        self._next_states[slot].copy_(transition.next_state.detach())
        self._terminated_values[slot] = transition.terminated
        self._truncated_values[slot] = transition.truncated
        self._next_masks[slot].copy_(transition.next_mask)
        self._cursor = (slot + 1) % self._capacity
        self._size = min(self._size + 1, self._capacity)

    def sample(self, batch_size: int) -> Batch:
        """Sample occupied slots without replacement and return new CPU tensors."""
        if type(batch_size) is not int or not 1 <= batch_size <= self._size:
            raise ValueError(f"Batch boyutu 1 ile kayıt sayısı ({self._size}) arasında olmalıdır.")

        slots = self._rng.sample(range(self._size), batch_size)
        indices = torch.tensor(slots, dtype=torch.int64, device="cpu")
        return Batch(
            states=self._states.index_select(0, indices),
            actions=self._actions.index_select(0, indices),
            rewards=self._rewards.index_select(0, indices),
            next_states=self._next_states.index_select(0, indices),
            terminated=self._terminated.index_select(0, indices),
            truncated=self._truncated.index_select(0, indices),
            next_masks=self._next_masks.index_select(0, indices),
        )
