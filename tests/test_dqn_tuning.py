"""Exercise the tuning workflow with synthetic results, without training."""

import csv
import json

import pytest

pytest.importorskip("torch")

from amiral_batti.rl.training import TrainingConfig, seed_manifest  # noqa: E402
from experiments import tune_dqn  # noqa: E402


@pytest.mark.parametrize("options,count", [
    ([], 6),
    (["--replay-capacities", "20000", "50000", "--train-every-values", "2", "4",
      "--target-sync-intervals", "100", "200"], 48),
])
def test_cli_cartesian_product_and_legacy_defaults(tmp_path, monkeypatch, options, count):
    def capture(base, combinations, seeds, output, **kwargs):
        cases = list(combinations)
        assert len(set(cases)) == count
        assert {case[:2] for case in cases} == {
            (rate, batch) for rate in (0.0001, 0.0005, 0.001) for batch in (32, 64)
        }
        expected = ({20000, 50000}, {2, 4}, {100, 200}) if options else ({20000}, {4}, {100})
        assert tuple({case[index] for case in cases} for index in (2, 3, 4)) == expected
        assert {case[-1] for case in cases} == {(64, 64)}
        assert base.board_size == "6x6" and base.max_env_steps == 30000 and base.eval_every_steps == 3000
        assert seeds == [2026] and kwargs["repeat_seeds"] == []
        return [{}]

    monkeypatch.setattr(tune_dqn, "grid_search", capture)
    assert tune_dqn.main(["--output-dir", str(tmp_path), *options]) == 0


def test_full_key_controls_repeat_selection_checkpoint_and_reporting(tmp_path, monkeypatch):
    legacy_candidates = [
        (0.0005, 64, 20000, 4, 100),
        (0.0005, 64, 50000, 4, 100),
        (0.0005, 64, 50000, 2, 100),
        (0.0005, 64, 50000, 2, 200),
    ]
    candidates = [(*key, (64, 64)) for key in legacy_candidates]
    candidates.append((*legacy_candidates[-1], (128, 128)))
    visited = []
    manifests = set()
    manifest_fn = seed_manifest

    def fake_run(config, output, **kwargs):
        assert "state" not in kwargs and "resume_from" not in kwargs
        assert (config.max_env_steps, config.episodes, config.eval_every_steps) == (240000, 240000, 12000)
        key = tuple(getattr(config, field) for field in tune_dqn.GRID_FIELDS)
        visited.append((key, config.seed, output))
        manifests.add(manifest_fn(config.board_size, config.eval_seed, config.eval_episodes, "validation"))
        (output / "best_model.pt").write_bytes(str((key, config.seed)).encode())
        return {
            "stop_reason": "step_budget", "env_steps": config.max_env_steps, "optimizer_steps": 100,
            "training_seconds": 8.0, "steps_per_second": 30000,
            "best_validation": {"episode": 5, "completion_rate": 1.0,
                                "mean_shots": 30 - candidates.index(key) + config.seed - 2026},
        }

    monkeypatch.setattr(tune_dqn, "run_experiment", fake_run)
    config = TrainingConfig(max_env_steps=240000, eval_every_steps=12000)
    ranked = tune_dqn.grid_search(config, [*legacy_candidates, candidates[-1]], [2026], tmp_path,
                                  repeat_seeds=[2027, 2028], top_k=2)
    assert len(manifests) == 1
    manifest, = manifests
    assert len(manifest) == 100 and all(seed.startswith("validation:9126:") for seed in manifest)
    assert [(key, seed) for key, seed, _ in visited[5:]] == [
        (key, seed) for key in reversed(candidates[-2:]) for seed in (2027, 2028)
    ]
    assert len({output for _, _, output in visited}) == 9
    assert [row["runs"] for row in ranked] == [3, 3]
    assert ranked[0]["seeds"] == [2026, 2027, 2028]
    assert ranked[0]["mean_shots"] == 27
    assert ranked[0]["mean_training_seconds"] == 8
    assert ranked[0]["mean_optimizer_steps"] == 100
    assert ranked[0]["mean_steps_per_second"] == 30000
    best = json.loads((tmp_path / "best_config.json").read_text())
    assert tuple(best["hyperparameters"][field] for field in tune_dqn.GRID_FIELDS[:-1]) == candidates[-1][:-1]
    assert best["hyperparameters"]["hidden_sizes"] == [128, 128]
    assert best["validation"]["num_parameters"] == 40484
    assert (tmp_path / "best_model.pt").read_bytes() == str((candidates[-1], 2026)).encode()
    with (tmp_path / "tuning_results.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert {int(row["estimated_replay_bytes"]) for row in rows} == {25000000, 62500000}
    assert {row["training_seconds"] for row in rows} == {"8.0"}
    assert {tuple(json.loads(row["hidden_sizes"])) for row in rows} == {(64, 64), (128, 128)}
    summary = json.loads((tmp_path / "tuning_summary.json").read_text())
    assert len(summary["grid"]) == 5 and len(summary["ranked"]) == 2


def test_8x8_architecture_cli_only_schedules_three_grid_runs(tmp_path, monkeypatch):
    def capture(base, combinations, seeds, output, **kwargs):
        assert (base.board_size, base.max_env_steps, base.eval_every_steps, base.eval_episodes) == ("8x8", 480000, 24000, 100)
        assert base.eval_seed == 9126 and base.epsilon_decay_steps == 20000
        assert list(combinations) == [(0.0005, 64, 20000, 4, 500, (width, width)) for width in (64, 128, 256)]
        assert seeds == [2026] and kwargs["repeat_seeds"] == []
        return [{}]

    monkeypatch.setattr(tune_dqn, "grid_search", capture)
    assert tune_dqn.main([
        "--output-dir", str(tmp_path), "--board-size", "8x8", "--device", "cpu", "--hidden-widths", "64", "128", "256",
        "--learning-rates", "0.0005", "--batch-sizes", "64", "--replay-capacities", "20000", "--train-every-values", "4",
        "--target-sync-intervals", "500", "--env-steps", "480000", "--validation-every-steps", "24000", "--eval-episodes", "100",
        "--epsilon-decay-steps", "20000", "--seeds", "2026", "--eval-seed", "9126",
    ]) == 0


def test_grid_rejects_run_that_stops_before_shared_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(tune_dqn, "run_experiment", lambda *args, **kwargs: {
        "stop_reason": "episode_budget", "env_steps": 99, "best_validation": {},
    })
    config = TrainingConfig(max_env_steps=100, eval_every_steps=10)
    with pytest.raises(RuntimeError, match="bütçesini tamamlamadı"):
        tune_dqn.grid_search(config, [(0.0005, 64)], [2026], tmp_path)
