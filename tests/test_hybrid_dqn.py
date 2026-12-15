"""Exercise hybrid training, checkpoint compatibility, inference, and CLI wiring."""

from dataclasses import replace
import json
import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from amiral_batti.agents.dqn import MaskedDQNAgent
from amiral_batti.agents.hybrid_dqn import HybridDQNAgent
from amiral_batti.config import CONFIGS
from amiral_batti.game import GameSession
from amiral_batti.generator import generate_board
from amiral_batti.rl.checkpoint import load_model_bundle, load_model_checkpoint, load_resume_checkpoint, save_resume_checkpoint
from amiral_batti.rl.csp_features import HybridObservationEncoder
from amiral_batti.rl.device import resolve_device
from amiral_batti.rl.encoder import HYBRID_ENCODER, NORMAL_ENCODER
from amiral_batti.rl.environment import BattleshipEnv, cell_to_action
from amiral_batti.rl.training import TrainingConfig, create_training_state, run_training, seed_manifest
from experiments import benchmark_csp_encoding, benchmark_training, train_dqn, tune_dqn


def config(**changes):
    return replace(TrainingConfig(
        encoder=HYBRID_ENCODER, episodes=2, max_shots=2, batch_size=2, replay_capacity=8,
        replay_warmup=2, train_every=1, target_sync_interval=2, eval_every=1, eval_episodes=1,
    ), **changes)


def test_hybrid_run_stores_truncated_state_without_resampling_and_loads_for_game(tmp_path):
    settings = config()
    state = create_training_state(settings)
    summary = train_dqn.run_experiment(settings, tmp_path, state=state, log_every=0)
    assert summary["env_steps"] == 4 and summary["optimizer_steps"] == 3
    counts = summary["csp_metrics"]
    assert counts["training"]["requests"] == 6 and counts["training"]["solver_calls"] == 5
    assert counts["training"]["cache_hits"] == 1
    assert counts["validation"]["requests"] == 4 and counts["validation"]["solver_calls"] == 3
    replay = state.replay.state_dict()["slots"]
    assert replay["truncated"].tolist() == [False, True, False, True]
    env = BattleshipEnv(CONFIGS["6x6"], max_shots=2)
    obs, _ = env.reset(seed=seed_manifest("6x6", settings.seed, 1, "train")[0])
    for action in replay["actions"][:2].tolist():
        obs, _, terminated, truncated, _ = env.step(action)
    features, mask = HybridObservationEncoder()(obs)
    assert truncated and not terminated and mask.any()
    assert torch.equal(replay["next_states"][1], features)
    assert torch.equal(replay["next_masks"][1], mask)

    for file in ("model.pt", "best_model.pt"):
        bundle = load_model_bundle(tmp_path / file)
        assert bundle.encoder == HYBRID_ENCODER and bundle.model.input_dim == 186
    assert json.loads((tmp_path/"config.json").read_text())["feature_spec"]["csp"]["n_samples"] == 1000
    with pytest.raises(ValueError, match="load_model_bundle"):
        load_model_checkpoint(tmp_path/"model.pt")
    agent = HybridDQNAgent.from_checkpoint(tmp_path/"best_model.pt")
    game = GameSession(agent, generate_board(CONFIGS["6x6"], seed="hybrid-smoke:6x6:0"))
    result = game.run()
    assert game.done and len({shot.cell for shot in result.history}) == result.shots


def test_hybrid_terminal_skips_csp_and_partial_step_limit_does_not_truncate(monkeypatch):
    settings = config(episodes=1, max_shots=None, replay_capacity=16)
    game = CONFIGS["6x6"]
    seed, = seed_manifest("6x6", settings.seed, 1, "train")
    board = generate_board(game, seed=seed)
    legal = [cell_to_action(cell, game.size) for cell in sorted(board.ship_cells)]
    actions = iter(legal)
    monkeypatch.setattr("amiral_batti.rl.training.select_action", lambda *args, **kwargs: next(actions))
    state = run_training(settings, validate=False)
    slots = state.replay.state_dict()["slots"]
    assert slots["terminated"][-1] and not slots["truncated"][-1]
    assert not slots["next_masks"][-1].any() and not slots["next_states"][-1, -game.num_cells:].any()
    assert state.csp_metrics["training"]["terminal_skips"] == 1
    assert state.csp_metrics["training"]["solver_calls"] == len(legal)
    actions = iter(legal)
    partial = run_training(replace(settings, max_env_steps=1), validate=False)
    slots = partial.replay.state_dict()["slots"]
    assert not slots["terminated"][0] and not slots["truncated"][0]
    assert not partial.at_boundary and slots["next_masks"][0].any()


def test_resume_recreates_same_replay_and_rejects_feature_mismatch(tmp_path):
    settings = config()
    uninterrupted = run_training(settings, validate=False)
    prefix = replace(settings, episodes=1)
    before = run_training(prefix, validate=False)
    path = tmp_path/"resume.pt"
    save_resume_checkpoint(path, prefix, before)
    with pytest.raises(ValueError, match="encoder"):
        load_resume_checkpoint(path, replace(settings, encoder=NORMAL_ENCODER))
    _, resumed = load_resume_checkpoint(path, settings)
    run_training(settings, resumed, validate=False)
    assert resumed.policy_rng.getstate() == uninterrupted.policy_rng.getstate()
    for key, tensor in uninterrupted.replay.state_dict()["slots"].items():
        assert torch.equal(tensor, resumed.replay.state_dict()["slots"][key])
    for before, after in zip(uninterrupted.trainer.online_network.parameters(), resumed.trainer.online_network.parameters()):
        assert torch.equal(before, after)
    payload = torch.load(path, weights_only=True)
    assert payload["schema"] == 2
    payload["feature_spec"]["csp"]["seed"] += 1
    torch.save(payload, path)
    with pytest.raises(ValueError, match="profili"):
        load_resume_checkpoint(path)


@pytest.mark.parametrize(("name", "width", "inputs"), [("8x8", 128, 328), ("10x10", 256, 510)])
def test_larger_hybrid_replay_forward_contract(name, width, inputs):
    settings = config(board_size=name, hidden_sizes=None)
    assert settings.hidden_sizes == (width, width)
    state = run_training(settings, validate=False)
    batch = state.replay.sample(2)
    assert batch.states.shape == (2, inputs)
    assert state.trainer.online_network(batch.states).shape == (2, CONFIGS[name].num_cells)
    assert state.optimizer_steps == 3


def test_validation_does_not_change_hybrid_training_streams():
    settings = config()
    training_only = run_training(settings, validate=False)
    with_validation = run_training(settings, validate=True)
    assert training_only.policy_rng.getstate() == with_validation.policy_rng.getstate()
    first, second = (s.replay.state_dict() for s in (training_only, with_validation))
    assert first["rng"] == second["rng"]
    for key, tensor in first["slots"].items():
        assert torch.equal(tensor, second["slots"][key])
    for first, second in zip(training_only.trainer.online_network.parameters(),
                             with_validation.trainer.online_network.parameters()):
        assert torch.equal(first, second)


@pytest.mark.parametrize("name", ["6x6", "8x8", "10x10"])
def test_released_normal_checkpoints_open_and_can_select_a_legal_action(name):
    path = Path(__file__).resolve().parents[1]/"models"/"masked_dqn"/name/"final-best.pt"
    model = load_model_checkpoint(path)
    game = GameSession(MaskedDQNAgent(model), generate_board(CONFIGS[name], seed="normal-smoke:v1"))
    game.step()
    game.step()
    assert game.shots == len(game.observation.shot_cells) == 2


def test_cli_threads_hybrid_option_without_changing_normal_default(monkeypatch, tmp_path):
    assert train_dqn.config_from_args(train_dqn.parse_args([])).encoder == NORMAL_ENCODER
    assert train_dqn.config_from_args(train_dqn.parse_args(["--encoder", HYBRID_ENCODER])).encoder == HYBRID_ENCODER

    def fake_benchmark(settings, **opts):
        assert settings.encoder == HYBRID_ENCODER and settings.hidden_sizes == (256, 256)
        return {"encoder": settings.encoder}

    def fake_grid(settings, *args, **kwargs):
        assert settings.encoder == HYBRID_ENCODER and settings.hidden_sizes == (256, 256)
        assert tune_dqn._replay_bytes(replace(settings, board_size="10x10")) == 83_880_000
        return [{}]

    monkeypatch.setattr(benchmark_training, "benchmark_device", fake_benchmark)
    monkeypatch.setattr(tune_dqn, "grid_search", fake_grid)
    for args, cli in ((["--device", "cpu"], benchmark_training), ([], tune_dqn)):
        assert cli.main([*args, "--board-size", "10x10", "--encoder", HYBRID_ENCODER,
                         "--output-dir", str(tmp_path)]) == 0


def test_cuda_hybrid_optimizer_step_and_portable_checkpoint(tmp_path):
    if torch.version.cuda is None and os.getenv("AMIRAL_BATTI_REQUIRE_CUDA") != "1":
        pytest.skip("Hybrid CUDA smoke requires the GPU Dev Container profile.")
    device = resolve_device("cuda")
    settings = config(episodes=1, device="cuda")
    state = create_training_state(settings)
    summary = train_dqn.run_experiment(settings, tmp_path, state=state, log_every=0)
    bundle = load_model_bundle(tmp_path/"model.pt")
    assert summary["optimizer_steps"] == 1
    assert summary["device"] == str(device)
    assert state.trainer.optimizer.state
    assert all(values["exp_avg"].device == device for values in state.trainer.optimizer.state.values())
    assert bundle.encoder == HYBRID_ENCODER
    assert next(bundle.model.parameters()).device.type == "cpu"


def test_encoding_benchmark_separates_cold_hit_and_solver_method(monkeypatch):
    from amiral_batti.observation import Observation
    obs = Observation(6, (2,))
    monkeypatch.setattr(benchmark_csp_encoding, "observation_cases", lambda *_: [("empty", obs)])
    result = benchmark_csp_encoding.benchmark_encoding(
        CONFIGS["6x6"], seed=2, boards=1, repeats=2, inference_device="cpu",
    )
    assert result["hybrid_latency_by_cache"]["cold"]["count"] == 2
    assert result["hybrid_latency_by_cache"]["hot"]["count"] == 2
    assert result["solver_latency_by_method"]["exact"]["count"] == 2
    assert all(r["hybrid_inference"]["policy_seconds"] > 0 for r in result["rows"])
    assert all(r["method"] is None and r["solver_seconds"] == 0 for r in result["rows"] if r["cache"] == "hot")
