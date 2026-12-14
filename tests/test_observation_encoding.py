"""Gözlem tensörleri, indeksler ve ortamla paylaşılan maske sözleşmesi."""

import pytest

from amiral_batti.board import Board, InvalidShotError, Placement, all_cells
from amiral_batti.config import CONFIGS, CONFIG_6X6, GameConfig
from amiral_batti.generator import generate_board
from amiral_batti.observation import CellState, Observation
from amiral_batti.rl.environment import BattleshipEnv, action_to_cell, cell_to_action

torch = pytest.importorskip("torch")

from amiral_batti.rl.encoder import encode_observation  # noqa: E402


@pytest.mark.parametrize("size", [6, 8, 10])
def test_action_indices_follow_board_row_order(size):
    for action, cell in enumerate(all_cells(size)):
        assert action_to_cell(action, size) == cell
        assert cell_to_action(cell, size) == action
    with pytest.raises(InvalidShotError):
        action_to_cell(-1, size)
    with pytest.raises(InvalidShotError):
        action_to_cell(size * size, size)


@pytest.mark.parametrize("cell", [(-1, 0), (0, 6), (6, 0), (0, -1), (1.0, 0), (0, True), (0,), None])
def test_invalid_cell_coordinates_are_rejected(cell):
    with pytest.raises(InvalidShotError):
        cell_to_action(cell, 6)


@pytest.mark.parametrize(("name", "num_features", "num_actions"), [
    ("6x6", 150, 36),
    ("8x8", 264, 64),
    ("10x10", 410, 100),
])
def test_encoding_shapes_dtypes_and_cpu_device(name, num_features, num_actions):
    config = CONFIGS[name]
    features, mask = encode_observation(Observation(config.size, config.ship_lengths))
    assert features.shape == (num_features,)
    assert mask.shape == (num_actions,)
    assert features.dtype == torch.float32
    assert mask.dtype == torch.bool
    assert features.device.type == mask.device.type == "cpu"
    assert mask.all().item()
    assert features[:num_actions].tolist() == [1.0] * num_actions
    assert features[num_actions:4 * num_actions].count_nonzero().item() == 0


def test_four_exclusive_channels_and_remaining_fleet_counts():
    board = Board(6, [Placement(0, 0, 2, True), Placement(1, 0, 2, True), Placement(2, 0, 3, True)])
    observation = Observation.for_board(board)
    initial, _ = encode_observation(observation)
    assert initial[-6:].tolist() == [0, 2, 1, 0, 0, 0]

    for cell in ((0, 0), (0, 1), (1, 0), (3, 3)):
        observation.apply(board.fire(cell))

    features, mask = encode_observation(observation)
    channels = features[:144].reshape(4, 36)
    assert channels.sum(dim=0).tolist() == [1.0] * 36
    assert channels[:, 2].tolist() == [1, 0, 0, 0]   # A1 ve B1 yanındaki C1 hâlâ bilinmiyor.
    assert channels[:, 21].tolist() == [0, 1, 0, 0]  # D4 ıskalandı.
    assert channels[:, 6].tolist() == [0, 0, 1, 0]   # A2 vuruldu, gemi ayakta.
    for action in (0, 1):
        assert channels[:, action].tolist() == [0, 0, 0, 1]  # A1 ve B1 battı.
    assert features[-6:].tolist() == [0, 1, 1, 0, 0, 0]
    assert mask.tolist() == [action not in (0, 1, 6, 21) for action in range(36)]


def test_same_public_hit_has_the_same_encoding_across_different_layouts():
    encodings = []
    for horizontal in (True, False):
        board = Board(3, [Placement(0, 0, 2, horizontal)])
        observation = Observation.for_board(board)
        observation.apply(board.fire((0, 0)))
        encodings.append(encode_observation(observation))

    (first_features, first_mask), (second_features, second_mask) = encodings
    assert torch.equal(first_features, second_features)
    assert torch.equal(first_mask, second_mask)


def test_environment_encoder_integration_masks_all_actions_on_termination():
    config = GameConfig("küçük", 3, (2,))
    seed = 8
    ship = generate_board(config, seed=seed).placements[0]
    first, last = [cell_to_action(cell, config.size) for cell in ship.cells]
    env = BattleshipEnv(config)

    observation, _ = env.reset(seed=seed)
    _, mask = encode_observation(observation)
    assert mask.all().item()

    observation, _, terminated, truncated, _ = env.step(first)
    _, mask = encode_observation(observation)
    assert (terminated, truncated) == (False, False)
    assert not mask[first].item()
    assert mask[last].item()

    observation, _, terminated, truncated, _ = env.step(last)
    features, mask = encode_observation(observation)
    assert (terminated, truncated) == (True, False)
    assert len(observation.unshot_cells()) == 7
    assert not mask.any().item()
    assert features[-config.size:].tolist() == [0, 0, 0]


def test_environment_encoder_integration_preserves_unshot_cells_on_truncation():
    env = BattleshipEnv(CONFIG_6X6, max_shots=1)
    env.reset(seed=8)
    observation, _, terminated, truncated, _ = env.step(21)
    _, mask = encode_observation(observation)
    assert (terminated, truncated) == (False, True)
    assert observation.is_shot((3, 3))
    assert mask.tolist() == [action != 21 for action in range(36)]


@pytest.mark.parametrize("config", list(CONFIGS.values()))
def test_every_encoding_matches_the_full_public_board_and_is_independent(config):
    env = BattleshipEnv(config)
    observation, _ = env.reset(seed=2026)
    cells = all_cells(config.size)
    for action in range(config.num_cells + 1):
        features, mask = encode_observation(observation)
        expected = [
            float(observation.state_of(cell) == channel)
            for channel in (CellState.UNKNOWN, CellState.MISS, CellState.HIT, CellState.SUNK)
            for cell in cells
        ]
        remaining = observation.remaining_ship_lengths
        expected.extend(remaining.count(length) for length in range(1, config.size + 1))
        assert features.tolist() == expected
        assert mask.tolist() == [not observation.done and not observation.is_shot(cell) for cell in cells]
        features.fill_(-1)
        mask.logical_not_()
        if observation.done:
            break
        observation, *_ = env.step(action)
    assert observation.done
