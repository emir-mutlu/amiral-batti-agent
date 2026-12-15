"""CPU replay transition validation, capacity, and sample isolation."""

from dataclasses import fields
from random import Random

import pytest

torch = pytest.importorskip("torch")

from amiral_batti.rl.replay_buffer import ReplayBuffer, Transition  # noqa: E402


def make_transition(value, **overrides):
    data = {
        "state": torch.full((2,), float(value), requires_grad=True),
        "action": 0,
        "reward": -1.0,
        "next_state": torch.full((2,), float(value + 1)),
        "terminated": False,
        "truncated": False,
        "next_mask": torch.tensor([False, True, True]),
        "action_mask": torch.tensor([True, True, True]),
    }
    data.update(overrides)
    return Transition(**data)


def test_transition_checks_current_mask_without_storing_it():
    transition = make_transition(0)
    assert [field.name for field in fields(transition)] == [
        "state", "action", "reward", "next_state", "terminated", "truncated", "next_mask",
    ]
    assert not hasattr(transition, "action_mask")
    assert not transition.next_mask[transition.action].item()
    with pytest.raises(ValueError, match="güncel maskede yasal"):
        make_transition(0, action=1, action_mask=torch.tensor([True, False, True]))


@pytest.mark.parametrize("action", [-1, 3, True, 1.0])
def test_transition_rejects_invalid_action_indices(action):
    with pytest.raises(ValueError, match="Python int"):
        make_transition(0, action=action)


def test_push_and_sample_keep_replay_storage_isolated():
    replay = ReplayBuffer(2, 2, 3, rng=Random(4))
    source = make_transition(3)
    replay.push(source)
    with torch.no_grad():
        source.state.fill_(99)
    source.next_state.fill_(99)
    source.next_mask.fill_(False)

    batch = replay.sample(1)
    assert batch.states.tolist() == [[3.0, 3.0]]
    assert batch.next_states.tolist() == [[4.0, 4.0]]
    assert batch.next_masks.tolist() == [[False, True, True]]
    assert not batch.states.requires_grad
    batch.states.fill_(11)
    batch.next_states.fill_(12)
    batch.actions.fill_(1)
    batch.next_masks.fill_(True)

    again = replay.sample(1)
    assert again.states.tolist() == [[3.0, 3.0]]
    assert again.next_states.tolist() == [[4.0, 4.0]]
    assert again.actions.tolist() == [0]
    assert again.next_masks.tolist() == [[False, True, True]]


def test_ring_overwrites_oldest_and_sampling_is_seeded_without_replacement():
    first = ReplayBuffer(3, 2, 3, rng=Random(19))
    second = ReplayBuffer(3, 2, 3, rng=Random(19))
    for value in range(8):
        first.push(make_transition(value))
        second.push(make_transition(value))

    assert len(first) == len(second) == 3
    sampled = first.sample(3).states[:, 0].tolist()
    assert set(sampled) == {5.0, 6.0, 7.0}
    assert second.sample(3).states[:, 0].tolist() == sampled


def test_batch_shapes_types_and_separate_end_flags():
    replay = ReplayBuffer(2, 2, 3, rng=Random(21))
    replay.push(make_transition(1, terminated=True, next_mask=torch.zeros(3, dtype=torch.bool)))
    replay.push(make_transition(2, truncated=True))
    batch = replay.sample(2).to(torch.device("cpu"))
    assert batch.states.shape == batch.next_states.shape == (2, 2)
    assert batch.next_masks.shape == (2, 3)
    for name, dtype in (
        ("states", torch.float32), ("next_states", torch.float32), ("rewards", torch.float32),
        ("actions", torch.int64), ("terminated", torch.bool), ("truncated", torch.bool), ("next_masks", torch.bool),
    ):
        tensor = getattr(batch, name)
        assert tensor.dtype == dtype and tensor.device.type == "cpu"
    assert batch.actions.shape == batch.rewards.shape == batch.terminated.shape == batch.truncated.shape == (2,)
    flags_by_state = dict(zip(batch.states[:, 0].tolist(), zip(batch.terminated.tolist(), batch.truncated.tolist())))
    assert flags_by_state == {1.0: (True, False), 2.0: (False, True)}


def test_invalid_shape_does_not_overwrite_and_insufficient_samples_raise():
    replay = ReplayBuffer(1, 2, 3, rng=Random(2))
    with pytest.raises(ValueError, match="kayıt sayısı"):
        replay.sample(1)
    replay.push(make_transition(5))
    with pytest.raises(ValueError, match="next_state"):
        replay.push(make_transition(6, next_state=torch.zeros(3)))
    with pytest.raises(ValueError, match="next_mask"):
        replay.push(make_transition(7, action_mask=torch.ones(2, dtype=torch.bool), next_mask=torch.ones(2, dtype=torch.bool)))
    assert replay.sample(1).states.tolist() == [[5.0, 5.0]]
    with pytest.raises(ValueError, match="kayıt sayısı"):
        replay.sample(2)


def test_restored_ring_scalar_writes_and_sampling_keep_the_same_order():
    replay = ReplayBuffer(3, 2, 3, rng=Random(19))
    for i in range(4):
        replay.push(make_transition(i))
    saved = replay.state_dict()
    restored = ReplayBuffer(3, 2, 3, rng=Random(0))
    restored.load_state_dict(saved)
    restored.push(make_transition(8, action=2, action_mask=torch.tensor([False, False, True]),
                                  reward=-2.5, truncated=True))
    slots = restored.state_dict()["slots"]
    assert slots["actions"].tolist() == [0, 2, 0]
    assert slots["rewards"].tolist() == [-1, -2.5, -1]
    assert slots["truncated"].tolist() == [False, True, False]
    assert not saved["slots"]["truncated"].any()
    indices = Random(19).sample(range(3), 3)
    batch = restored.sample(3)
    assert batch.to("cpu") is batch
    for name, tensor in slots.items():
        assert torch.equal(getattr(batch, name), tensor[indices])
