"""Model and resume round trips, validation selection, and boundary safety."""

from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from amiral_batti.rl.checkpoint import (  # noqa: E402
    load_model_checkpoint, load_resume_checkpoint, save_model_checkpoint, save_resume_checkpoint,
)
from amiral_batti.rl.training import TrainingConfig, create_training_state, run_training  # noqa: E402
from experiments.train_dqn import run_experiment  # noqa: E402


def config(**overrides):
    base = TrainingConfig(
        episodes=4, max_shots=2, batch_size=2, replay_capacity=3, replay_warmup=2, train_every=1,
        epsilon_decay_steps=8, target_sync_interval=2, eval_episodes=1, eval_every=1,
    )
    return replace(base, **overrides)


def assert_same_model(first, second):
    for name, value in first.state_dict().items():
        torch.testing.assert_close(value, second.state_dict()[name], rtol=0, atol=0)


@pytest.mark.parametrize("sizes", [(64, 64), (128, 96)])
def test_model_round_trip_and_schema_and_shape_errors(tmp_path, sizes):
    settings = config(hidden_sizes=sizes)
    state = create_training_state(settings)
    model = state.trainer.online_network
    path = tmp_path / "model.pt"
    save_model_checkpoint(path, model, settings.board_size)
    loaded = load_model_checkpoint(path, board_size="6x6")
    assert loaded.hidden_sizes == sizes
    features = torch.arange(150, dtype=torch.float32).unsqueeze(0)
    torch.testing.assert_close(model(features), loaded(features), rtol=0, atol=0)
    with pytest.raises(ValueError, match="tahta boyutu"):
        load_model_checkpoint(path, board_size="8x8")
    content = torch.load(path, weights_only=True)
    assert content["hidden_sizes"] == sizes
    name = next(iter(content["weights"]))
    content["weights"][name] = torch.zeros(2)
    torch.save(content, path)
    with pytest.raises(ValueError, match="tensör biçimi"):
        load_model_checkpoint(path)
    content["schema"] = -1
    torch.save(content, path)
    with pytest.raises(ValueError, match="şema"):
        load_model_checkpoint(path)


def test_failed_atomic_checkpoint_write_keeps_previous_bytes(tmp_path, monkeypatch):
    settings = config()
    state = create_training_state(settings)
    path = tmp_path / "model.pt"
    save_model_checkpoint(path, state.trainer.online_network, settings.board_size)
    previous = path.read_bytes()

    def broken_save(_contents, file):
        file.write(b"incomplete")
        raise OSError("simulated write failure")

    monkeypatch.setattr(torch, "save", broken_save)
    with pytest.raises(OSError, match="simulated"):
        save_model_checkpoint(path, state.trainer.online_network, settings.board_size)
    assert path.read_bytes() == previous
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("sizes", [(64, 64), (128, 96)])
def test_split_resume_matches_continuous_training_and_ring_rng(tmp_path, sizes):
    settings = config(hidden_sizes=sizes)
    continuous = run_training(settings)
    prefix = replace(settings, episodes=2)
    state = run_training(prefix)
    path = tmp_path / "resume.pt"
    save_resume_checkpoint(path, prefix, state)
    with pytest.raises(ValueError, match="hidden_sizes"):
        load_resume_checkpoint(path, replace(settings, hidden_sizes=(32, 32)))
    _, restored = load_resume_checkpoint(path, settings)
    assert restored.episodes == 2 and restored.best is not None
    resumed = run_training(settings, restored)
    assert (resumed.episodes, resumed.env_steps, resumed.optimizer_steps) == (
        continuous.episodes, continuous.env_steps, continuous.optimizer_steps,
    )
    assert_same_model(continuous.trainer.online_network, resumed.trainer.online_network)
    assert_same_model(continuous.trainer.target_network, resumed.trainer.target_network)
    assert continuous.policy_rng.getstate() == resumed.policy_rng.getstate()
    expected, actual = continuous.replay.state_dict(), resumed.replay.state_dict()
    assert (expected["cursor"], expected["rng"]) == (actual["cursor"], actual["rng"])
    assert all(torch.equal(value, actual["slots"][name]) for name, value in expected["slots"].items())
    assert torch.equal(continuous.replay.sample(2).states, resumed.replay.sample(2).states)
    for first, second in zip(continuous.trainer.optimizer.state.values(), resumed.trainer.optimizer.state.values()):
        assert all(torch.equal(first[name], second[name]) for name in first)


def test_legacy_checkpoints_without_hidden_sizes_default_to_64(tmp_path):
    settings = config(episodes=1)
    original = run_training(settings)
    model_path, resume_path = tmp_path / "model.pt", tmp_path / "resume.pt"
    save_model_checkpoint(model_path, original.trainer.online_network, settings.board_size)
    save_resume_checkpoint(resume_path, settings, original)
    model = torch.load(model_path, weights_only=True)
    model.pop("hidden_sizes")
    torch.save(model, model_path)
    resume = torch.load(resume_path, weights_only=True)
    resume["config"].pop("hidden_sizes")
    torch.save(resume, resume_path)
    legacy_model = load_model_checkpoint(model_path)
    restored_config, restored = load_resume_checkpoint(resume_path)
    assert legacy_model.hidden_sizes == restored_config.hidden_sizes == (64, 64)
    assert_same_model(original.trainer.online_network, legacy_model)
    assert_same_model(original.trainer.online_network, restored.trainer.online_network)
    assert restored.optimizer_steps == original.optimizer_steps


def test_worse_validation_preserves_best_file_and_resume_copies_earlier_best(tmp_path, monkeypatch):
    first = tmp_path / "first"
    first.mkdir()
    observed = []

    def validation(_online, _board, seeds, **_):
        if not observed:
            observed.append(seeds)
            return [{"seed": seeds[0], "shots": 8, "reward": -8.0, "terminated": True, "truncated": False}]
        if len(observed) == 1:
            observed.append((first / "best_model.pt").read_bytes())
        assert seeds == observed[0]
        return [{"seed": seeds[0], "shots": 2, "reward": -2.0, "terminated": False, "truncated": True}]

    monkeypatch.setattr("amiral_batti.rl.training.evaluate_model", validation)
    settings = config(episodes=2)
    summary = run_experiment(settings, first, checkpoint_every=1, log_every=0)
    assert summary["best_validation"]["episode"] == 1
    assert (first / "best_model.pt").read_bytes() == observed[1]

    next_settings = replace(settings, episodes=3)
    path = first / "resume.pt"
    _, state = load_resume_checkpoint(path, next_settings)
    resumed = tmp_path / "resumed"
    resumed.mkdir()
    result = run_experiment(next_settings, resumed, state=state, resume_from=path, log_every=0)
    assert result["best_validation"] == summary["best_validation"]
    assert_same_model(load_model_checkpoint(first / "best_model.pt"), load_model_checkpoint(resumed / "best_model.pt"))


def test_graceful_stop_commits_the_last_completed_boundary(tmp_path, monkeypatch):
    import amiral_batti.rl.training as training

    select_action = training.select_action
    interrupted = False

    def first_action(*args, **kwargs):
        nonlocal interrupted
        interrupted = True
        return select_action(*args, **kwargs)

    monkeypatch.setattr(training, "select_action", first_action)
    settings = config()
    summary = run_experiment(settings, tmp_path, checkpoint_every=100, log_every=0, stop_requested=lambda: interrupted)
    assert summary["stop_reason"] == "interrupted"
    assert summary["resume_env_steps"] == 2
    _, restored = load_resume_checkpoint(Path(tmp_path) / "resume.pt")
    assert (restored.episodes, restored.env_steps) == (1, 2)
    assert (tmp_path / "best_model.pt").exists()
