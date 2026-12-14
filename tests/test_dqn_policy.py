"""Exploration and greedy selection use the same legal-action mask."""

from random import Random

import pytest

torch = pytest.importorskip("torch")

from amiral_batti.rl.network import QNetwork  # noqa: E402
from amiral_batti.rl.policy import select_action  # noqa: E402


@pytest.fixture
def policy_network():
    network = QNetwork(2, 4)
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.zero_()
        network.layers[-1].bias.copy_(torch.tensor([100.0, 2.0, 5.0, 5.0]))
    return network


def test_greedy_ignores_illegal_maximum_breaks_ties_and_returns_python_int(policy_network):
    mask = torch.tensor([False, True, True, True])
    action = select_action(policy_network, torch.zeros(2), mask, epsilon=0, rng=Random(1))
    assert type(action) is int
    assert action == 2


def test_seeded_exploration_chooses_only_legal_actions(policy_network, monkeypatch):
    def unexpected_forward(_states):
        pytest.fail("Exploration called the network's forward method.")

    monkeypatch.setattr(policy_network, "forward", unexpected_forward)
    state = torch.zeros(2)
    mask = torch.tensor([False, True, False, True])

    def sequence(seed):
        rng = Random(seed)
        return [select_action(policy_network, state, mask, epsilon=1, rng=rng) for _ in range(16)]

    first = sequence(7)
    assert sequence(7) == first
    assert set(first) == {1, 3}
    assert all(type(action) is int for action in first)


def test_intermediate_epsilon_uses_rng_to_choose_the_branch(policy_network):
    state = torch.zeros(2)
    mask = torch.tensor([False, True, True, True])
    exploration_rng = Random(1)
    expected_rng = Random(1)
    assert expected_rng.random() < 0.5
    expected = expected_rng.choice([1, 2, 3])
    assert select_action(policy_network, state, mask, epsilon=0.5, rng=exploration_rng) == expected
    assert select_action(policy_network, state, mask, epsilon=0.5, rng=Random(2)) == 2


@pytest.mark.parametrize("epsilon", [-0.01, 1.01, float("nan"), float("inf"), "0.5", True])
def test_invalid_epsilon_is_rejected(policy_network, epsilon):
    with pytest.raises(ValueError, match="epsilon"):
        select_action(policy_network, torch.zeros(2), torch.ones(4, dtype=torch.bool), epsilon=epsilon, rng=Random(1))


@pytest.mark.parametrize("epsilon", [0, 1])
def test_empty_mask_is_rejected_in_both_branches(policy_network, epsilon):
    with pytest.raises(ValueError, match="yasal atış yok"):
        select_action(policy_network, torch.zeros(2), torch.zeros(4, dtype=torch.bool), epsilon=epsilon, rng=Random(1))


def test_greedy_finiteness_check_only_considers_legal_actions(policy_network):
    with torch.no_grad():
        policy_network.layers[-1].bias[0] = torch.nan
    mask = torch.tensor([False, True, True, True])
    assert select_action(policy_network, torch.zeros(2), mask, epsilon=0, rng=Random(7)) == 2
    mask[0] = True
    with pytest.raises(FloatingPointError, match="sonlu"):
        select_action(policy_network, torch.zeros(2), mask, epsilon=0, rng=Random(7))
