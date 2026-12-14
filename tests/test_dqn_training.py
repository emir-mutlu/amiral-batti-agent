"""Deterministic Bellman, device, and one-step DQN integration tests."""

import os
from math import isfinite
from random import Random

import pytest

from amiral_batti.config import CONFIG_6X6
from amiral_batti.rl.environment import BattleshipEnv

torch = pytest.importorskip("torch")

from amiral_batti.rl.device import resolve_device  # noqa: E402
from amiral_batti.rl.encoder import encode_observation  # noqa: E402
from amiral_batti.rl.network import QNetwork  # noqa: E402
from amiral_batti.rl.policy import select_action  # noqa: E402
from amiral_batti.rl.replay_buffer import Batch, ReplayBuffer, Transition  # noqa: E402
from amiral_batti.rl.trainer import DQNTrainer, compute_bellman_targets  # noqa: E402


def make_batch(next_states, next_masks, terminated, truncated):
    size = len(next_states)
    return Batch(
        states=torch.zeros((size, len(next_states[0])), dtype=torch.float32),
        actions=torch.zeros(size, dtype=torch.int64),
        rewards=torch.full((size,), -1.0, dtype=torch.float32),
        next_states=torch.tensor(next_states, dtype=torch.float32),
        terminated=torch.tensor(terminated, dtype=torch.bool),
        truncated=torch.tensor(truncated, dtype=torch.bool),
        next_masks=torch.tensor(next_masks, dtype=torch.bool),
    )


def zero_network(input_dim, num_actions):
    network = QNetwork(input_dim, num_actions)
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.zero_()
    return network


def test_bellman_masks_illegal_q_and_bootstraps_from_truncation_only_when_not_terminated():
    batch = make_batch(
        [[-2.0, 9.0, -5.0], [float("nan"), 0.0, 0.0], [99.0, 4.0, 1.0]],
        [[True, False, True], [False, False, False], [False, True, True]],
        terminated=[False, True, False],
        truncated=[False, False, True],
    )
    targets = compute_bellman_targets(torch.nn.Identity(), batch, gamma=0.9)
    torch.testing.assert_close(targets, torch.tensor([-2.8, -1.0, 2.6]))
    assert not targets.requires_grad


def test_all_terminal_batch_never_evaluates_target_network():
    class UnusedNetwork(torch.nn.Module):
        def forward(self, _states):
            pytest.fail("The target network received a terminal row.")

    batch = make_batch([[0.0, 1.0]], [[False, False]], terminated=[True], truncated=[False])
    targets = compute_bellman_targets(UnusedNetwork(), batch, gamma=1.0)
    torch.testing.assert_close(targets, batch.rewards)


@pytest.mark.parametrize("truncated", [False, True])
def test_nonterminal_rows_require_legal_next_actions(truncated):
    batch = make_batch([[0.0, 1.0]], [[False, False]], terminated=[False], truncated=[truncated])
    with pytest.raises(ValueError, match="yasal atış yok"):
        compute_bellman_targets(torch.nn.Identity(), batch, gamma=1.0)


@pytest.mark.parametrize("bad_q", [float("inf"), float("-inf"), float("nan")])
def test_nonfinite_legal_next_values_raise(bad_q):
    batch = make_batch([[bad_q, 1.0]], [[True, False]], terminated=[False], truncated=[False])
    with pytest.raises(FloatingPointError, match="sonlu"):
        compute_bellman_targets(torch.nn.Identity(), batch, gamma=1.0)


@pytest.mark.parametrize("terminated", [[False, False, False], [False, True, False]])
def test_masked_targets_preserve_order_and_input_tensors(terminated):
    batch = make_batch(
        [[-3.0, float("nan"), -2.0], [float("inf"), 3.0, 1.0], [1.0, 8.0, 4.0]],
        [[True, False, True], [False, True, True], [True, False, True]],
        terminated=terminated, truncated=[False, False, True],
    )
    original = batch.next_states.clone()
    result = compute_bellman_targets(torch.nn.Identity(), batch, gamma=0.5, device=torch.device("cpu"))
    assert result.tolist() == [-2.0, -1.0 if terminated[1] else 0.5, 1.0]
    assert batch.rewards.tolist() == [-1.0] * 3
    torch.testing.assert_close(batch.next_states, original, equal_nan=True)


def test_optimizer_updates_online_only_and_syncs_after_two_successful_steps():
    trainer = DQNTrainer(zero_network(2, 2), target_sync_interval=2)
    online = list(trainer.online_network.parameters())
    target = list(trainer.target_network.parameters())
    initial = [param.detach().clone() for param in online]
    assert all(torch.equal(src, dst) and src.data_ptr() != dst.data_ptr() for src, dst in zip(online, target))
    assert not trainer.target_network.training
    assert all(not parameter.requires_grad for parameter in target)
    optimized = {id(param) for group in trainer.optimizer.param_groups for param in group["params"]}
    assert optimized == {id(parameter) for parameter in online}

    terminal = make_batch([[0.0, 1.0]], [[False, False]], terminated=[True], truncated=[False])
    assert trainer.train_step(terminal) == pytest.approx(0.5)
    assert trainer.update_count == 1
    assert any(not torch.equal(old, param) for old, param in zip(initial, online))
    assert all(torch.equal(old, param) for old, param in zip(initial, target))

    invalid = make_batch([[0.0, 1.0]], [[False, False]], terminated=[False], truncated=[False])
    with pytest.raises(ValueError, match="yasal atış yok"):
        trainer.train_step(invalid)
    assert trainer.update_count == 1
    assert all(torch.equal(old, param) for old, param in zip(initial, target))

    assert isfinite(trainer.train_step(terminal))
    assert trainer.update_count == 2
    assert all(torch.equal(src, dst) for src, dst in zip(online, target))
    assert all(parameter.grad is None for parameter in target)


def test_nonfinite_loss_leaves_optimizer_and_sync_counter_unchanged():
    trainer = DQNTrainer(zero_network(2, 2), target_sync_interval=1)
    batch = make_batch([[0.0, 1.0]], [[False, False]], terminated=[True], truncated=[False])
    batch.states.fill_(float("nan"))
    with pytest.raises(FloatingPointError, match="kayıp|kaybı"):
        trainer.train_step(batch)
    assert trainer.update_count == 0
    assert not trainer.optimizer.state


@pytest.mark.parametrize("bad_gradient", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_gradient_leaves_optimizer_and_sync_counter_unchanged(bad_gradient):
    trainer = DQNTrainer(zero_network(2, 2), target_sync_interval=1)
    batch = make_batch([[0.0, 1.0]], [[False, False]], terminated=[True], truncated=[False])

    def corrupt_one_value(grad):
        grad = grad.clone()
        grad[0] = bad_gradient
        return grad

    trainer.online_network.layers[-1].bias.register_hook(corrupt_one_value)
    with pytest.raises(FloatingPointError, match="gradyan"):
        trainer.train_step(batch)
    assert trainer.update_count == 0
    assert not trainer.optimizer.state


def test_device_policies_when_cuda_is_unavailable(monkeypatch, caplog):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("cpu") == torch.device("cpu")
    assert resolve_device("auto") == torch.device("cpu")
    assert "torch.cuda.is_available() False" in caplog.text
    with pytest.raises(RuntimeError, match="CUDA istendi"):
        resolve_device("cuda")
    with pytest.raises(ValueError, match="cpu, cuda veya auto"):
        resolve_device("unknown")


def test_device_checks_cuda_computation_and_reports_probe_failure(monkeypatch, caplog):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    def allocate(*_args, **_kwargs):
        raise RuntimeError("CUDA test kernel failure")

    monkeypatch.setattr(torch, "ones", allocate)
    assert resolve_device("auto") == torch.device("cpu")
    assert "CUDA test kernel failure" in caplog.text
    with pytest.raises(RuntimeError, match="CUDA istendi.*CUDA test kernel failure"):
        resolve_device("cuda")


def run_single_update(device):
    env = BattleshipEnv(CONFIG_6X6, max_shots=2)
    observation, _ = env.reset(seed="dqn:6x6:0")
    initial_state, initial_mask = encode_observation(observation)
    state, mask = initial_state, initial_mask
    network = zero_network(state.numel(), CONFIG_6X6.num_cells)
    with torch.no_grad():
        network.layers[-1].bias[21] = 4.0
    trainer = DQNTrainer(network, device=device, target_sync_interval=2)
    replay = ReplayBuffer(4, state.numel(), mask.numel(), rng=Random(11))
    policy_rng = Random(12)

    for step, epsilon in enumerate((0.0, 1.0)):
        action = select_action(trainer.online_network, state, mask, epsilon=epsilon, rng=policy_rng)
        assert mask[action].item()
        if step == 0:
            assert action == 21
        observation, reward, terminated, truncated, _ = env.step(action)
        next_state, next_mask = encode_observation(observation)
        assert not next_mask[action].item()
        replay.push(Transition(
            state=state,
            action=action,
            reward=reward,
            next_state=next_state,
            terminated=terminated,
            truncated=truncated,
            next_mask=next_mask,
            action_mask=mask,
        ))
        state, mask = next_state, next_mask

    assert (terminated, truncated) == (False, True)
    reset_observation, _ = env.reset(seed="dqn:6x6:1")
    reset_state, reset_mask = encode_observation(reset_observation)
    batch = replay.sample(2)
    assert batch.states.device.type == "cpu"
    final_index = batch.truncated.nonzero(as_tuple=True)[0].item()
    assert torch.equal(batch.next_states[final_index], state)
    assert torch.equal(batch.next_masks[final_index], mask)
    assert not torch.equal(batch.next_states[final_index], reset_state)
    assert not torch.equal(batch.next_masks[final_index], reset_mask)

    targets = compute_bellman_targets(trainer.target_network, batch.to(trainer.device), gamma=1.0)
    torch.testing.assert_close(targets.cpu(), torch.tensor([-1.0, -1.0]))
    before = trainer.online_network.layers[-1].bias.detach().clone()
    loss = trainer.train_step(batch)
    assert isfinite(loss) and loss > 0
    assert trainer.update_count == 1
    assert not torch.equal(trainer.online_network.layers[-1].bias, before)
    assert torch.equal(trainer.target_network.layers[-1].bias, before)
    return trainer


def test_environment_encoder_policy_replay_and_trainer_on_cpu():
    trainer = run_single_update("cpu")
    assert trainer.device.type == "cpu"


def test_cuda_optimizer_step():
    if torch.version.cuda is None and os.getenv("AMIRAL_BATTI_REQUIRE_CUDA") != "1":
        pytest.skip("CPU PyTorch wheel detected. A CUDA optimizer step requires the GPU Dev Container profile.")

    device = resolve_device("cuda")
    trainer = run_single_update(device)
    torch.cuda.synchronize(device)
    parameter = trainer.online_network.layers[-1].bias
    assert parameter.device == device
    assert trainer.target_network.layers[-1].bias.device == device
    assert trainer.optimizer.state[parameter]["exp_avg"].device == device

    # Exercise the CPU replay path with only a subset of rows sent to CUDA.
    batch = make_batch(
        [[-4.0, 9.0], [float("nan"), 0.0], [0.0, 8.0]],
        [[True, False], [False, False], [True, True]],
        terminated=[False, True, False], truncated=[True, False, False],
    )
    targets = compute_bellman_targets(torch.nn.Identity(), batch, gamma=0.5, device=device)
    assert targets.device == device
    assert targets.tolist() == [-3.0, -1.0, 3.0]
