"""Deterministic DQN training, validation, CLI, and device integration tests."""

from dataclasses import replace
import json
import os
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")

from amiral_batti.agents.dqn import MaskedDQNAgent  # noqa: E402
from amiral_batti.config import CONFIG_6X6  # noqa: E402
from amiral_batti.game import GameSession  # noqa: E402
from amiral_batti.generator import generate_board  # noqa: E402
from amiral_batti.rl.checkpoint import load_model_checkpoint  # noqa: E402
from amiral_batti.rl.encoder import encode_observation  # noqa: E402
from amiral_batti.rl.environment import BattleshipEnv, cell_to_action  # noqa: E402
from amiral_batti.rl.training import (  # noqa: E402
    TrainingConfig, create_training_state, epsilon_at_step, evaluate_model, run_training, seed_manifest,
)
from experiments import benchmark_training, train_dqn, tune_dqn  # noqa: E402


def tiny_config(**overrides):
    base = TrainingConfig(
        episodes=3, max_shots=2, batch_size=2, replay_capacity=8, replay_warmup=2, train_every=2,
        epsilon_decay_steps=4, target_sync_interval=2, eval_every=1, eval_episodes=1,
    )
    return replace(base, **overrides)


def assert_weights_match(first, second):
    for name, value in first.state_dict().items():
        torch.testing.assert_close(value, second.state_dict()[name], rtol=0, atol=0)


def test_seeded_loop_epsilon_warmup_and_update_frequency():
    config = tiny_config(epsilon_start=0.8, epsilon_end=0.2)
    assert [epsilon_at_step(config, index) for index in (0, 2, 4, 6, 8)] == pytest.approx([1, .8, .5, .2, .2])
    recorded = [[], []]

    def train(rows):
        def capture(_state, row):
            rows.append({key: val for key, val in row.items() if key not in {"seconds", "steps_per_second"}})

        return run_training(config, validate=False, on_episode=capture)

    first, second = (train(rows) for rows in recorded)
    assert recorded[0] == recorded[1]
    assert (first.episodes, first.env_steps, first.optimizer_steps) == (3, 6, 3)
    assert [row["optimizer_steps"] for row in recorded[0]] == [1, 2, 3]
    assert torch.equal(first.replay.state_dict()["slots"]["actions"], second.replay.state_dict()["slots"]["actions"])
    assert_weights_match(first.trainer.online_network, second.trainer.online_network)


def test_global_step_limit_keeps_real_truncated_and_partial_transitions():
    config = tiny_config(max_env_steps=3)
    rows = []
    state = run_training(config, validate=False, on_episode=lambda _, row: rows.append(row))
    assert (state.episodes, state.env_steps, state.stop_reason, state.at_boundary) == (1, 3, "step_budget", False)
    assert rows[0]["truncated"] and not rows[0]["partial"]
    assert rows[1]["partial"] and not rows[1]["truncated"]

    seeds = seed_manifest(config.board_size, config.seed, 2, "train")
    env = BattleshipEnv(CONFIG_6X6, max_shots=2)
    env.reset(seed=seeds[0])
    slots = state.replay.state_dict()["slots"]
    for action in slots["actions"][:2].tolist():
        observation, _, _, truncated, _ = env.step(action)
    final, mask = encode_observation(observation)
    assert truncated and slots["truncated"].tolist() == [False, True, False]
    assert torch.equal(slots["next_states"][1], final)
    assert torch.equal(slots["next_masks"][1], mask)
    reset, _ = env.reset(seed=seeds[1])
    assert not torch.equal(encode_observation(reset)[0], final)


def test_natural_finish_stores_terminal_observation_with_an_empty_mask(monkeypatch):
    config = tiny_config(episodes=1, max_shots=None, replay_capacity=16)
    seed, = seed_manifest(config.board_size, config.seed, 1, "train")
    board = generate_board(CONFIG_6X6, seed=seed)
    shots = iter(cell_to_action(cell, board.size) for cell in sorted(board.ship_cells))
    monkeypatch.setattr("amiral_batti.rl.training.select_action", lambda *_args, **_kwargs: next(shots))
    state = run_training(config, validate=False)
    slots = state.replay.state_dict()["slots"]
    assert state.episodes == 1 and state.env_steps == CONFIG_6X6.total_ship_cells
    assert slots["terminated"][-1].item() and not slots["truncated"][-1].item()
    assert not slots["next_masks"][-1].any().item()


def test_evaluation_isolates_rng_optimizer_replay_and_model():
    config = tiny_config(episodes=1)
    state = run_training(config, validate=False)
    model = state.trainer.online_network
    before = {name: value.clone() for name, value in model.state_dict().items()}
    policy_rng = state.policy_rng.getstate()
    replay = state.replay.state_dict()
    torch_rng = torch.get_rng_state()
    counters = state.episodes, state.env_steps, state.optimizer_steps
    validation = seed_manifest(config.board_size, config.eval_seed, 2, "validation")
    train = seed_manifest(config.board_size, config.seed, 2, "train")
    test = seed_manifest(config.board_size, config.test_seed, 2, "test")
    assert not (set(validation) & set(train) or set(validation) & set(test) or set(train) & set(test))
    assert evaluate_model(model, config.board_size, validation) == evaluate_model(model, config.board_size, validation)
    assert model.training and all(torch.equal(before[name], value) for name, value in model.state_dict().items())
    assert state.policy_rng.getstate() == policy_rng and state.replay.state_dict()["rng"] == replay["rng"]
    assert all(torch.equal(value, state.replay.state_dict()["slots"][name]) for name, value in replay["slots"].items())
    assert torch.equal(torch_rng, torch.get_rng_state())
    assert counters == (state.episodes, state.env_steps, state.optimizer_steps)


def test_validation_manifest_is_fixed_and_early_stopping_is_optional(monkeypatch):
    manifests = []

    def tied_validation(_network, _board_size, seeds, **_):
        manifests.append(seeds)
        return [{"shots": 8, "terminated": True}]

    monkeypatch.setattr("amiral_batti.rl.training.evaluate_model", tied_validation)
    state = run_training(tiny_config(episodes=5, early_stopping_patience=2))
    assert state.stop_reason == "early_stopping" and state.episodes == 3
    assert state.best["episode"] == 1
    assert len(manifests) == 3 and all(manifest == manifests[0] for manifest in manifests)
    assert run_training(tiny_config(episodes=4)).episodes == 4


def test_gradient_clipping_applies_before_optimizer_step():
    config = tiny_config(episodes=1, max_grad_norm=0.01)
    state = run_training(config, validate=False)
    grads = [parameter.grad.flatten() for parameter in state.trainer.online_network.parameters()]
    assert torch.linalg.vector_norm(torch.cat(grads)).item() <= 0.010001


def test_training_cli_writes_run_and_agent_uses_legal_cells(tmp_path):
    args = [
        "--device", "cpu", "--episodes", "2", "--max-shots", "2", "--batch-size", "2",
        "--replay-capacity", "8", "--replay-warmup", "2", "--train-every", "1",
        "--target-sync-interval", "2", "--eval-episodes", "1", "--eval-every", "1", "--output-dir", str(tmp_path),
        "--hidden-sizes", "16", "32", "--threads", "1",
    ]
    previous = torch.get_num_threads()
    assert train_dqn.main(args) == 0
    assert torch.get_num_threads() == previous
    run_dir, = tmp_path.iterdir()
    assert {"config.json", "train_metrics.csv", "eval_metrics.csv", "summary.json",
            "model.pt", "best_model.pt", "resume.pt"} <= {path.name for path in run_dir.iterdir()}
    summary = json.loads((run_dir / "summary.json").read_text())
    assert json.loads((run_dir / "config.json").read_text())["threads"] == summary["threads"] == 1
    assert (summary["env_steps"], summary["optimizer_steps"]) == (4, 3)
    model = load_model_checkpoint(run_dir / "model.pt")
    assert model.hidden_sizes == (16, 32)
    assert summary["hidden_sizes"] == [16, 32]
    assert summary["num_parameters"] == sum(p.numel() for p in model.parameters())
    session = GameSession(MaskedDQNAgent(model), generate_board(CONFIG_6X6, seed="adapter"), max_shots=2)
    first, second = session.step(), session.step()
    assert first.cell != second.cell


def test_tuning_scopes_cpu_threads_even_on_failure(tmp_path, monkeypatch):
    previous = torch.get_num_threads()
    requested = 2 if previous == 1 else 1

    def fail(*args, **kwargs):
        assert torch.get_num_threads() == requested
        raise RuntimeError("interrupted grid")

    monkeypatch.setattr(tune_dqn, "grid_search", fail)
    with pytest.raises(RuntimeError, match="interrupted grid"):
        tune_dqn.main(["--threads", str(requested), "--output-dir", str(tmp_path)])
    assert torch.get_num_threads() == previous


@pytest.mark.parametrize("cli", [train_dqn, tune_dqn])
def test_invalid_thread_count_rejected_before_starting_run(cli, tmp_path):
    with pytest.raises(SystemExit) as exc:
        cli.main(["--threads", "0", "--output-dir", str(tmp_path)])
    assert exc.value.code == 2
    assert not list(tmp_path.iterdir())


def test_classic_cli_does_not_import_torch():
    script = """
import builtins
import sys

original_import = builtins.__import__

def guarded_import(name, *args, **kwargs):
    if name.split('.')[0] == 'torch':
        raise AssertionError('Classic code attempted to import torch')
    return original_import(name, *args, **kwargs)

builtins.__import__ = guarded_import
from amiral_batti.agents import make_agent
from amiral_batti.cli import main
assert make_agent('random').name == 'random'
try:
    main(['--help'])
except SystemExit as exc:
    assert exc.code == 0
assert 'torch' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True)


def test_benchmark_uses_identical_step_budget_and_disables_validation(monkeypatch):
    calls = []

    def fake_training(config, state=None, *, validate):
        calls.append((config.device, config.max_env_steps, config.hidden_sizes, validate))
        if state is not None:
            state.env_steps = config.max_env_steps

    monkeypatch.setattr(benchmark_training, "run_training", fake_training)
    config = tiny_config(max_env_steps=12, hidden_sizes=(128, 128))
    report = benchmark_training.benchmark_device(config, repeats=2, warmup_steps=3, threads=1)
    assert calls == [("cpu", steps, (128, 128), False) for steps in (3, 12, 12)]
    assert [row["env_steps"] for row in report["repeats"]] == [12, 12]
    assert report["hidden_sizes"] == (128, 128)
    assert report["max_process_rss_kib"] > 0 and report["peak_torch_vram_bytes"] is None
    with pytest.raises(ValueError, match="açık cpu/cuda"):
        benchmark_training.benchmark_device(replace(config, device="auto"), repeats=2, warmup_steps=3, threads=1)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("board,batch_size", [("8x8", 64), ("8x8", 128), ("8x8", 256), ("10x10", 64)])
def test_benchmark_cli_keeps_requested_device_and_matched_config(monkeypatch, tmp_path, device, board, batch_size):
    def fake_benchmark(config, **options):
        assert (config.board_size, config.device, config.hidden_sizes) == (board, device, (128, 128))
        assert (config.seed, config.learning_rate, config.target_sync_interval) == (2026, 0.00025, 500)
        assert (config.max_env_steps, config.batch_size, config.train_every, config.replay_capacity) == (
            8000, batch_size, 4, 20000,
        )
        assert options == {"repeats": 3, "warmup_steps": 1000, "threads": 4}
        return {"device": config.device}

    monkeypatch.setattr(benchmark_training, "benchmark_device", fake_benchmark)
    assert benchmark_training.main([
        "--device", device, "--board-size", board, "--hidden-sizes", "128", "128", "--batch-size", str(batch_size),
        "--warmup-env-steps", "1000", "--env-steps", "8000", "--repeats", "3", "--threads", "4",
        "--seed", "2026", "--learning-rate", "0.00025", "--target-sync-interval", "500",
        "--output-dir", str(tmp_path),
    ]) == 0
    assert len(list(tmp_path.glob(f"benchmark-{device}-*/benchmark.json"))) == 1


def test_benchmark_cli_preserves_legacy_defaults(monkeypatch, tmp_path):
    def fake_benchmark(config, **options):
        assert (config.board_size, config.hidden_sizes, config.max_env_steps) == ("6x6", (64, 64), 8000)
        assert (config.learning_rate, config.target_sync_interval) == (0.001, 100)
        assert config.batch_size == 64
        assert options == {"repeats": 3, "warmup_steps": 768, "threads": 1}
        return {}

    monkeypatch.setattr(benchmark_training, "benchmark_device", fake_benchmark)
    assert benchmark_training.main(["--device", "cpu", "--output-dir", str(tmp_path)]) == 0


def test_benchmark_reports_cuda_peak_and_throughput_without_running_on_gpu(monkeypatch):
    from types import SimpleNamespace

    device = torch.device("cuda:0")
    syncs = []
    clock = iter((10.0, 12.0, 20.0, 24.0))
    peaks = iter((1024, 2048))
    monkeypatch.setattr(benchmark_training, "perf_counter", lambda: next(clock))
    monkeypatch.setattr(benchmark_training, "create_training_state",
                        lambda config: SimpleNamespace(trainer=SimpleNamespace(device=device)))
    monkeypatch.setattr(benchmark_training, "run_metadata", lambda config, state: {"device": str(device)})
    monkeypatch.setattr(benchmark_training.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=1))
    monkeypatch.setattr(torch.cuda, "synchronize", syncs.append)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda _: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _: next(peaks))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "Mock CUDA")

    def fake_train(config, state, *, validate):
        assert not validate
        state.env_steps, state.optimizer_steps, state.episodes = config.max_env_steps, 2, 1

    monkeypatch.setattr(benchmark_training, "run_training", fake_train)
    report = benchmark_training.benchmark_device(tiny_config(device="cuda", max_env_steps=8),
                                                 repeats=2, warmup_steps=0, threads=1)
    assert syncs == [device] * 4
    assert report["median_seconds"] == 3.0
    assert report["median_steps_per_second"] == 3.0
    assert report["median_optimizer_steps_per_second"] == 0.75
    assert report["peak_torch_vram_bytes"] == 2048


def test_grid_uses_common_budget_and_validation_and_ranks_multiple_seeds(tmp_path, monkeypatch):
    seen = []

    def fake_run(config, output, **_):
        seen.append(config)
        (output / "best_model.pt").write_bytes(str(config.batch_size).encode())
        return {
            "stop_reason": "step_budget", "env_steps": config.max_env_steps, "optimizer_steps": 1,
            "best_validation": {"episode": 2, "completion_rate": 1.0, "mean_shots": float(config.batch_size + config.seed)},
        }

    monkeypatch.setattr(tune_dqn, "run_experiment", fake_run)
    base = tiny_config(max_env_steps=12, eval_every_steps=4)
    ranked = tune_dqn.grid_search(base, [(0.001, 4), (0.001, 2)], [1, 2], tmp_path, repeat_seeds=[3], top_k=1)
    assert len(seen) == 5 and ranked[0]["runs"] == 3
    assert ranked[0]["batch_size"] == 2
    assert ranked[0]["mean_shots"] == pytest.approx(4)
    assert ranked[0]["std_mean_shots"] == pytest.approx((2 / 3) ** .5)
    assert {(config.max_env_steps, config.eval_every_steps, config.eval_seed) for config in seen} == {(12, 4, base.eval_seed)}
    assert (tmp_path / "best_model.pt").read_bytes() == b"2"
    assert (tmp_path / "tuning_results.csv").is_file() and (tmp_path / "best_config.json").is_file()


def test_cuda_training_loop_optimizer_step_and_portable_model(tmp_path):
    if torch.version.cuda is None and os.getenv("AMIRAL_BATTI_REQUIRE_CUDA") != "1":
        pytest.skip("CPU PyTorch wheel detected. Run the CUDA smoke in the GPU Dev Container.")
    from amiral_batti.rl.checkpoint import save_model_checkpoint

    config = tiny_config(episodes=2, device="cuda")
    state = create_training_state(config)
    parameter = state.trainer.online_network.layers[-1].bias
    initial = parameter.detach().clone()
    run_training(config, state, validate=False)
    torch.cuda.synchronize(state.trainer.device)
    assert state.optimizer_steps == 2
    assert parameter.is_cuda and state.trainer.optimizer.state[parameter]["exp_avg"].is_cuda
    assert not torch.equal(parameter, initial)
    path = tmp_path / "model.pt"
    save_model_checkpoint(path, state.trainer.online_network, config.board_size)
    restored = load_model_checkpoint(path, device="cpu")
    features = torch.zeros((1, 150))
    torch.testing.assert_close(
        restored(features), state.trainer.online_network(features.to(state.trainer.device)).cpu(), atol=1e-5, rtol=1e-5,
    )
