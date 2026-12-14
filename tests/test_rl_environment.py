"""RL ortamının açık gözlem, atış ve oyun yaşam döngüsü sözleşmesi."""

import pytest

from amiral_batti.board import Board, InvalidShotError, Placement, ShotOutcome, ShotResult, all_cells
from amiral_batti.config import CONFIG_6X6, GameConfig
from amiral_batti.game import GameOverError
from amiral_batti.generator import generate_board
from amiral_batti.observation import CellState
from amiral_batti.rl.environment import BattleshipEnv, cell_to_action


def test_same_seed_repeats_transitions_after_reset():
    config = CONFIG_6X6
    seed = "tekrarlanabilir:6x6"
    actions = range(config.num_cells)

    def play(env):
        observation, info = env.reset(seed=seed)
        assert observation.history == []
        assert info == {"shots": 0, "remaining_ship_count": 3}
        transitions = []
        for action in actions:
            observation, reward, terminated, truncated, info = env.step(action)
            assert reward == -1.0
            assert not truncated
            transitions.append((observation.history[-1], terminated, info))
            if terminated:
                break
        assert transitions[-1][1]
        return transitions

    env = BattleshipEnv(config)
    first = play(env)
    assert play(env) == first
    assert play(BattleshipEnv(config)) == first


def test_returned_observations_and_info_are_isolated():
    env = BattleshipEnv(CONFIG_6X6)
    initial, initial_info = env.reset(seed=42)
    initial.apply(ShotOutcome((0, 0), ShotResult.MISS))
    initial_info["shots"] = 99

    first, _, _, _, first_info = env.step(0)
    assert first_info["shots"] == 1
    assert first.num_shots == 1
    second, _, _, _, _ = env.step(1)
    assert first.num_shots == 1
    first.history.clear()
    first.shot_cells.clear()
    assert second.num_shots == 2
    assert second.shot_cells == {(0, 0), (0, 1)}
    with pytest.raises(InvalidShotError):
        env.step(0)
    third, _, _, _, _ = env.step(2)
    assert third.shot_cells == {(0, 0), (0, 1), (0, 2)}


def test_observation_copy_does_not_replay_history_or_share_mutable_collections(monkeypatch):
    config = GameConfig("copy", 3, (2, 2))
    env = BattleshipEnv(config)
    env.reset(seed=7)
    board = generate_board(config, seed=7)
    miss = next(cell for cell in all_cells(config.size) if cell not in board.ship_cells)
    for cell in (miss, *board.placements[0].cells):
        observation, _, _, _, info = env.step(cell_to_action(cell, config.size))
    assert info["remaining_ship_count"] == 1
    monkeypatch.setattr(type(observation), "apply", lambda *_: pytest.fail("Replayed the history"))
    snapshot = observation.copy()
    for name in ("misses", "hits", "sunk_cells", "sunk_ships", "history", "shot_cells"):
        assert getattr(snapshot, name) == getattr(observation, name)
        getattr(snapshot, name).clear()
        assert getattr(observation, name)


@pytest.mark.parametrize("action", [-1, 36, 1.0, 1.5, "1", True, False, None, (0, 1)])
def test_invalid_action_does_not_advance_the_game(action):
    env = BattleshipEnv(CONFIG_6X6, max_shots=1)
    env.reset(seed=7)
    with pytest.raises(InvalidShotError):
        env.step(action)
    observation, reward, terminated, truncated, info = env.step(0)
    assert observation.shot_cells == {(0, 0)}
    assert (reward, terminated, truncated, info["shots"]) == (-1.0, False, True, 1)


def test_repeated_shot_does_not_spend_the_remaining_budget():
    env = BattleshipEnv(CONFIG_6X6, max_shots=2)
    env.reset(seed=7)
    first, _, _, _, _ = env.step(0)
    with pytest.raises(InvalidShotError):
        env.step(0)
    second, _, terminated, truncated, info = env.step(1)
    assert second.history[:1] == first.history
    assert second.shot_cells == {(0, 0), (0, 1)}
    assert (terminated, truncated, info["shots"]) == (False, True, 2)


@pytest.mark.parametrize("max_shots", [True, False, 2.0, "2"])
def test_max_shots_requires_an_integer(max_shots):
    with pytest.raises(TypeError):
        BattleshipEnv(CONFIG_6X6, max_shots=max_shots)


@pytest.mark.parametrize("max_shots", [-1, 0, 37])
def test_max_shots_must_fit_the_board(max_shots):
    with pytest.raises(ValueError):
        BattleshipEnv(CONFIG_6X6, max_shots=max_shots)


def test_step_requires_reset():
    with pytest.raises(GameOverError):
        BattleshipEnv(CONFIG_6X6).step(0)


@pytest.mark.parametrize("max_shots", [2, 4, None])
def test_sinking_the_last_ship_terminates_even_at_the_shot_limit(max_shots):
    config = GameConfig("küçük", 2, (2,))
    seed = 5
    ship = generate_board(config, seed=seed).placements[0]
    first, last = [cell_to_action(cell, config.size) for cell in ship.cells]
    env = BattleshipEnv(config, max_shots=max_shots)
    env.reset(seed=seed)
    observation, reward, terminated, truncated, info = env.step(first)
    assert observation.state_of(ship.cells[0]) is CellState.HIT
    assert (reward, terminated, truncated, info["shots"]) == (-1.0, False, False, 1)

    observation, reward, terminated, truncated, info = env.step(last)
    assert observation.done
    assert (reward, terminated, truncated) == (-1.0, True, False)
    assert info == {"shots": 2, "remaining_ship_count": 0}
    with pytest.raises(GameOverError):
        env.step(last)


def test_truncation_keeps_the_final_observation_and_requires_reset():
    env = BattleshipEnv(CONFIG_6X6, max_shots=1)
    env.reset(seed=21)
    observation, _, terminated, truncated, info = env.step(21)
    assert (terminated, truncated) == (False, True)
    assert observation.shot_cells == {(3, 3)}
    assert not observation.done
    assert info["shots"] == 1
    with pytest.raises(GameOverError):
        env.step(22)
    fresh, _ = env.reset(seed=21)
    assert fresh.num_shots == 0


def test_equal_public_outcomes_do_not_reveal_different_layouts(monkeypatch):
    config = GameConfig("küçük", 3, (2,))
    layouts = {
        "yatay": Placement(0, 0, 2, True),
        "dikey": Placement(0, 0, 2, False),
    }

    def board_for_seed(config, *, seed):
        return Board(config.size, [layouts[seed]])

    monkeypatch.setattr("amiral_batti.rl.environment.generate_board", board_for_seed)
    public_results = []
    for seed in layouts:
        env = BattleshipEnv(config)
        initial, initial_info = env.reset(seed=seed)
        observation, reward, terminated, truncated, info = env.step(0)
        assert initial_info == {"shots": 0, "remaining_ship_count": 1}
        assert info == {"shots": 1, "remaining_ship_count": 1}
        assert observation.history == [ShotOutcome((0, 0), ShotResult.HIT)]
        assert observation.sunk_ships == []
        public_results.append((vars(initial), vars(observation), reward, terminated, truncated))

    assert public_results[0] == public_results[1]
