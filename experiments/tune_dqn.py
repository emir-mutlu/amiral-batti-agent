"""Rank independent DQN runs on one validation manifest using grid search."""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import shutil
from statistics import mean, pstdev

from amiral_batti.config import CONFIGS
from amiral_batti.rl.csp_features import encoder_metadata
from amiral_batti.rl.device import resolve_device
from amiral_batti.rl.encoder import feature_dimensions
from amiral_batti.rl.network import count_parameters, normalize_hidden_sizes
from amiral_batti.rl.training import TrainingConfig, validation_rank
from experiments.train_dqn import (
    DEFAULT_OUTPUT, add_encoder_argument, add_thread_argument, cpu_threads, create_run_dir, run_experiment,
    stop_on_sigint, write_json,
)

GRID_FIELDS = ("learning_rate", "batch_size", "replay_capacity", "train_every", "target_sync_interval", "hidden_sizes")
PERFORMANCE_FIELDS = ("training_seconds", "optimizer_steps", "steps_per_second")


def _combination_key(row: dict) -> tuple:
    return tuple(row[field] for field in GRID_FIELDS)


def _replay_bytes(config: TrainingConfig) -> int:
    """Estimate preallocated CPU replay tensor bytes, excluding process overhead."""
    features, actions = feature_dimensions(config.board_size, config.encoder)
    return config.replay_capacity * (2 * features * 4 + actions + 8 + 4 + 2)


def aggregate_runs(rows: list[dict]) -> list[dict]:
    groups = {}
    for row in rows:
        groups.setdefault(_combination_key(row), []).append(row)
    scores = []
    for key, runs in groups.items():
        completions = [row["completion_rate"] for row in runs]
        shots = [row["mean_shots"] for row in runs]
        representative = max(runs, key=validation_rank)
        performance = {}
        for field in PERFORMANCE_FIELDS:
            values = [row.get(field) for row in runs]
            performance[f"mean_{field}"] = mean(values) if None not in values else None
        scores.append({
            **dict(zip(GRID_FIELDS, key)), **performance,
            "estimated_replay_bytes": representative["estimated_replay_bytes"],
            "estimated_replay_mib": representative["estimated_replay_mib"],
            "num_parameters": representative["num_parameters"],
            "runs": len(runs), "seeds": sorted(row["seed"] for row in runs),
            "completion_rate": mean(completions), "std_completion_rate": pstdev(completions),
            "mean_shots": mean(shots), "std_mean_shots": pstdev(shots),
            "representative_run": representative["run_dir"], "representative_seed": representative["seed"],
        })
    return sorted(scores, key=validation_rank, reverse=True)


def grid_search(base: TrainingConfig, combinations, seeds, output: Path, *, repeat_seeds=(), top_k=1,
                stop_requested=None) -> list[dict]:
    if base.max_env_steps is None or base.eval_every_steps is None or base.early_stopping_patience:
        raise ValueError("Grid search eşit atış ve validation bütçesi gerektirir. Erken durdurmayı kapat.")
    normalized = []
    for combination in combinations:
        key = tuple(combination)
        if len(key) == 2:
            key += (base.replay_capacity, base.train_every, base.target_sync_interval)
        if len(key) == 5:
            key += (base.hidden_sizes,)
        if len(key) != len(GRID_FIELDS):
            raise ValueError("Grid kombinasyonu iki, beş veya altı parametre içermelidir.")
        normalized.append((*key[:-1], normalize_hidden_sizes(key[-1])))
    combinations = tuple(dict.fromkeys(normalized))
    seeds, repeat_seeds = tuple(seeds), tuple(repeat_seeds)
    if (not combinations or not seeds or top_k <= 0 or set(seeds) & set(repeat_seeds)
            or len(set(seeds)) != len(seeds) or len(set(repeat_seeds)) != len(repeat_seeds)):
        raise ValueError("Grid, tekrarsız tohumlar ve pozitif top-k gerektirir.")
    requested_device = base.device
    device = resolve_device(requested_device).type
    base = replace(base, episodes=base.max_env_steps, device=device)
    candidate_configs = {
        key: replace(base, **dict(zip(GRID_FIELDS, key))) for key in combinations
    }
    input_dim, num_actions = feature_dimensions(base.board_size, base.encoder)
    if any(type(seed) is not int or seed < 0 for seed in (*seeds, *repeat_seeds)):
        raise ValueError("Grid tohumları negatif olmayan tam sayı olmalıdır.")
    columns = (
        "stage", "learning_rate", "batch_size", "seed", "env_steps", "optimizer_steps", "best_episode",
        "completion_rate", "mean_shots", "run_dir", "replay_capacity", "train_every", "target_sync_interval",
        "training_seconds", "steps_per_second", "estimated_replay_bytes", "estimated_replay_mib",
        "hidden_sizes", "num_parameters", "encoder",
    )
    rows = []

    with (output / "tuning_results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()

        def stage(name, candidates, stage_seeds):
            for key in candidates:
                for seed in stage_seeds:
                    if stop_requested is not None and stop_requested():
                        return False
                    config = replace(candidate_configs[key], seed=seed)
                    run_dir = create_run_dir(output, name)
                    summary = run_experiment(config, run_dir, stop_requested=stop_requested, log_every=0)
                    if summary["stop_reason"] == "interrupted":
                        return False
                    if summary["env_steps"] != base.max_env_steps or summary["best_validation"] is None:
                        raise RuntimeError("Grid koşusu ortak atış ve validation bütçesini tamamlamadı.")
                    best = summary["best_validation"]
                    replay_bytes = _replay_bytes(config)
                    row = {
                        "stage": name, **dict(zip(GRID_FIELDS, key)), "seed": seed,
                        "env_steps": summary["env_steps"], **{field: summary.get(field) for field in PERFORMANCE_FIELDS},
                        "best_episode": best["episode"], "completion_rate": best["completion_rate"],
                        "mean_shots": best["mean_shots"], "run_dir": str(run_dir),
                        "estimated_replay_bytes": replay_bytes, "estimated_replay_mib": replay_bytes / 1024**2,
                        "num_parameters": count_parameters(input_dim, num_actions, config.hidden_sizes),
                        "encoder": config.encoder,
                    }
                    rows.append(row)
                    writer.writerow({**row, "hidden_sizes": json.dumps(config.hidden_sizes)})
                    file.flush()
            return True

        if not stage("grid", combinations, seeds):
            return []
        grid_scores = aggregate_runs(rows)
        if repeat_seeds:
            shortlist = [_combination_key(row) for row in grid_scores[:top_k]]
            if not stage("repeat", shortlist, repeat_seeds):
                return []
            ranked = aggregate_runs([row for row in rows if _combination_key(row) in shortlist])
        else:
            ranked = grid_scores

    write_json(output / "tuning_summary.json", {
        "grid": grid_scores, "ranked": ranked, "feature_spec": encoder_metadata(base.encoder),
    })
    best = ranked[0]
    run_dir = Path(best["representative_run"])
    config = replace(candidate_configs[_combination_key(best)], seed=best["representative_seed"])
    write_json(output / "best_config.json", {
        "hyperparameters": vars(config), "validation": best, "seeds": seeds, "repeat_seeds": repeat_seeds,
        "validation_every_steps": config.eval_every_steps, "requested_device": requested_device,
        "feature_spec": encoder_metadata(config.encoder),
    })
    temporary = output / ".best_model.pt.tmp"
    try:
        shutil.copyfile(run_dir / "best_model.pt", temporary)
        temporary.replace(output / "best_model.pt")
    finally:
        temporary.unlink(missing_ok=True)
    return ranked


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_thread_argument(parser)
    add_encoder_argument(parser)
    defaults = TrainingConfig()
    parser.add_argument("--board-size", choices=CONFIGS, default=defaults.board_size)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--learning-rates", nargs="+", type=float, default=[0.0001, 0.0005, 0.001])
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[32, 64])
    parser.add_argument("--replay-capacities", nargs="+", type=int, default=[defaults.replay_capacity])
    parser.add_argument("--train-every-values", nargs="+", type=int, default=[defaults.train_every])
    parser.add_argument("--target-sync-intervals", nargs="+", type=int, default=[defaults.target_sync_interval])
    parser.add_argument("--hidden-widths", nargs="+", type=int, metavar="WIDTH",
                        help="Use WIDTH for both hidden layers. Defaults to 64 64 when omitted.")
    parser.add_argument("--epsilon-decay-steps", type=int, default=defaults.epsilon_decay_steps)
    parser.add_argument("--seeds", nargs="+", type=int, default=[2026])
    parser.add_argument("--repeat-seeds", nargs="+", type=int, default=[])
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--env-steps", type=int, default=30_000)
    parser.add_argument("--validation-every-steps", type=int, default=3000)
    parser.add_argument("--eval-seed", type=int, default=9126)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    base = TrainingConfig(board_size=args.board_size, device=args.device,
                          max_env_steps=args.env_steps, eval_every_steps=args.validation_every_steps,
                          eval_seed=args.eval_seed, eval_episodes=args.eval_episodes,
                          epsilon_decay_steps=args.epsilon_decay_steps, encoder=getattr(args, "encoder", defaults.encoder))
    sizes = [normalize_hidden_sizes((width, width)) for width in args.hidden_widths] if args.hidden_widths else [base.hidden_sizes]
    output = create_run_dir(args.output_dir, "tune")
    print(output, flush=True)
    combinations = product(args.learning_rates, args.batch_sizes, args.replay_capacities,
                           args.train_every_values, args.target_sync_intervals, sizes)
    with cpu_threads(args.threads), stop_on_sigint() as cancelled:
        scores = grid_search(
            base, combinations, args.seeds, output, repeat_seeds=args.repeat_seeds, top_k=args.top_k,
            stop_requested=cancelled,
        )
    return 0 if scores else 130


if __name__ == "__main__":
    raise SystemExit(main())
