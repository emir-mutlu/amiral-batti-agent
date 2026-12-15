"""Train Masked DQN and write an isolated local run directory."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
from dataclasses import asdict, fields, replace
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import signal
import subprocess
from tempfile import mkdtemp

import torch

from amiral_batti.config import CONFIGS, get_config
from amiral_batti.rl.checkpoint import (
    load_resume_checkpoint, read_resume_config, save_model_checkpoint, save_resume_checkpoint,
)
from amiral_batti.rl.csp_features import encoder_metadata
from amiral_batti.rl.encoder import ENCODERS
from amiral_batti.rl.training import TrainingConfig, create_training_state, epsilon_at_step, run_training, seed_manifest

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "artifacts" / "rl"


def add_thread_argument(parser: argparse.ArgumentParser) -> None:
    def positive_threads(value):
        count = int(value)
        if count < 1:
            raise argparse.ArgumentTypeError("Thread sayısı pozitif olmalıdır.")
        return count

    parser.add_argument("--threads", type=positive_threads,
                        help="PyTorch CPU threads for this run. Defaults to the current PyTorch setting.")


@contextmanager
def cpu_threads(threads: int | None):
    """Scope the PyTorch intra-op thread count to one experiment."""
    previous = torch.get_num_threads()
    if threads is None or threads == previous:
        yield
        return
    torch.set_num_threads(threads)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def add_training_arguments(parser: argparse.ArgumentParser) -> None:
    add_thread_argument(parser)
    add_encoder_argument(parser)
    parser.add_argument("--board-size", choices=CONFIGS, default=argparse.SUPPRESS)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default=argparse.SUPPRESS)
    parser.add_argument("--hidden-sizes", nargs=2, type=int, metavar=("FIRST", "SECOND"), default=argparse.SUPPRESS)
    for name in (
        "episodes", "batch_size", "replay_capacity", "replay_warmup", "train_every", "epsilon_decay_steps",
        "target_sync_interval", "max_shots", "max_env_steps", "seed", "eval_seed", "test_seed", "eval_episodes",
        "eval_every", "early_stopping_patience",
    ):
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=argparse.SUPPRESS)
    for name in ("learning_rate", "gamma", "epsilon_start", "epsilon_end"):
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=argparse.SUPPRESS)
    clipping = parser.add_mutually_exclusive_group()
    clipping.add_argument("--max-grad-norm", type=float, default=argparse.SUPPRESS)
    clipping.add_argument("--no-gradient-clipping", dest="max_grad_norm", action="store_const",
                          const=None, default=argparse.SUPPRESS)


def add_encoder_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--encoder", choices=ENCODERS, default=argparse.SUPPRESS,
                        help="Observation feature contract. Defaults to observation-v1 for new runs.")


def config_from_args(args: argparse.Namespace, base: TrainingConfig | None = None) -> TrainingConfig:
    names = {field.name for field in fields(TrainingConfig)}
    overrides = {key: value for key, value in vars(args).items() if key in names}
    return TrainingConfig(**overrides) if base is None else replace(base, **overrides)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_training_arguments(parser)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=10, help="Log every N episodes, or 0 for quiet.")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--plot", action="store_true", help="Generate learning curves with the existing plots extra.")
    args = parser.parse_args(argv)
    if args.checkpoint_every <= 0 or args.log_every < 0:
        parser.error("checkpoint-every pozitif, log-every negatif olmayan bir tam sayı olmalıdır.")
    return args


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=False)


def create_run_dir(root: Path, label: str) -> Path:
    root = Path(root).expanduser().resolve()
    if root.is_relative_to(ROOT):
        probe = root / "_run_guard_" / "resume.pt"
        if _git("check-ignore", "--quiet", "--", str(probe.relative_to(ROOT))).returncode != 0:
            raise ValueError("Depo içindeki çıktı dizini Git tarafından yok sayılmalıdır.")
    root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path(mkdtemp(prefix=f"{label}-{timestamp}-", dir=root))


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_metadata(config: TrainingConfig, state) -> dict:
    status = _git("status", "--porcelain")
    revision = _git("rev-parse", "HEAD")
    network = state.trainer.online_network
    return {
        "training": asdict(config), "device": str(state.trainer.device), "threads": torch.get_num_threads(),
        "feature_spec": encoder_metadata(config.encoder),
        "model_dimensions": [network.input_dim, network.num_actions],
        "hidden_sizes": network.hidden_sizes,
        "num_parameters": sum(parameter.numel() for parameter in network.parameters() if parameter.requires_grad),
        "python": platform.python_version(), "torch": str(torch.__version__),
        "git_revision": revision.stdout.strip() if revision.returncode == 0 else None,
        "git_dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
    }


@contextmanager
def stop_on_sigint():
    """Defer Ctrl+C until the current episode and its checkpoint finish."""
    requested = False

    def handler(_signum, _frame):
        nonlocal requested
        requested = True

    previous = signal.signal(signal.SIGINT, handler)
    try:
        yield lambda: requested
    finally:
        signal.signal(signal.SIGINT, previous)


def run_experiment(
    config: TrainingConfig,
    run_dir: Path,
    *,
    state=None,
    resume_from: Path | None = None,
    checkpoint_every: int = 100,
    log_every: int = 10,
    stop_requested=None,
) -> dict:
    """Write one run while the shared training loop owns learning."""
    state = create_training_state(config) if state is None else state
    network = state.trainer.online_network
    metadata = run_metadata(config, state)
    metadata.update({
        "checkpoint_every": checkpoint_every, "log_every": log_every,
        "parent_resume": str(resume_from.resolve()) if resume_from else None,
        "validation_seeds": seed_manifest(config.board_size, config.eval_seed, config.eval_episodes, "validation"),
    })
    write_json(run_dir / "config.json", metadata)
    train_columns = (
        "episode", "seed", "shots", "reward", "mean_loss", "epsilon_start", "epsilon_end", "terminated",
        "truncated", "partial", "env_steps", "optimizer_steps", "seconds", "steps_per_second",
    )
    eval_columns = ("episode", "env_steps", "seed", "shots", "reward", "terminated", "truncated")
    last_saved = None

    def save_boundary(current) -> None:
        nonlocal last_saved
        if current.at_boundary and current.env_steps != last_saved:
            save_resume_checkpoint(run_dir / "resume.pt", config, current)
            last_saved = current.env_steps

    def save_best(current) -> None:
        if current.best_weights is not None:
            save_model_checkpoint(
                run_dir / "best_model.pt", network, config.board_size, weights=current.best_weights,
                metadata={"validation": current.best, "hyperparameters": current.best.get("hyperparameters", asdict(config))},
                encoder=config.encoder,
            )

    with ((run_dir / "train_metrics.csv").open("w", newline="", encoding="utf-8") as train_file,
          (run_dir / "eval_metrics.csv").open("w", newline="", encoding="utf-8") as eval_file):
        train_csv = csv.DictWriter(train_file, fieldnames=train_columns)
        eval_csv = csv.DictWriter(eval_file, fieldnames=eval_columns)
        train_csv.writeheader()
        eval_csv.writeheader()

        def on_validation(current, episode, rows, improved):
            for row in rows:
                eval_csv.writerow({"episode": episode, "env_steps": current.env_steps, **row})
            eval_file.flush()
            if improved:
                save_best(current)

        def on_episode(current, row):
            train_csv.writerow(row)
            train_file.flush()
            max_shots = config.max_shots or get_config(config.board_size).num_cells
            near_step_limit = config.max_env_steps is not None and config.max_env_steps - current.env_steps < max_shots
            if current.at_boundary and (
                current.episodes % checkpoint_every == 0 or current.stop_reason or near_step_limit
            ):
                save_boundary(current)
            if log_every and (row["episode"] % log_every == 0 or current.stop_reason):
                rolling = sum(current.recent_shots) / len(current.recent_shots) if current.recent_shots else None
                elapsed = current.training_seconds
                steps_per_second = current.env_steps / elapsed if elapsed else 0.0
                score = current.best or {}
                print(
                    f"episode={row['episode']} env_steps={current.env_steps} optimizer_steps={current.optimizer_steps} "
                    f"epsilon={row['epsilon_end']:.3f} rolling_shots={rolling} loss={row['mean_loss']} "
                    f"best_completion={score.get('completion_rate')} best_shots={score.get('mean_shots')} "
                    f"elapsed={elapsed + current.validation_seconds:.1f}s throughput={steps_per_second:.1f} steps/s",
                    flush=True,
                )

        save_best(state)
        save_boundary(state)
        run_training(config, state, on_episode=on_episode, on_validation=on_validation, stop_requested=stop_requested)
        save_boundary(state)

    save_model_checkpoint(run_dir / "model.pt", network, config.board_size, encoder=config.encoder,
                          metadata={"episode": state.episodes})
    summary = {
        "device": str(state.trainer.device), "threads": metadata["threads"], "stop_reason": state.stop_reason,
        "hidden_sizes": network.hidden_sizes, "num_parameters": metadata["num_parameters"],
        "episodes": state.episodes, "env_steps": state.env_steps, "optimizer_steps": state.optimizer_steps,
        "mean_shots": state.completed_shots / state.episodes if state.episodes else None,
        "mean_reward": state.completed_reward / state.episodes if state.episodes else None,
        "mean_loss": state.loss_sum / state.optimizer_steps if state.optimizer_steps else None,
        "next_epsilon": epsilon_at_step(config, state.env_steps),
        "training_seconds": state.training_seconds, "validation_seconds": state.validation_seconds,
        "steps_per_second": state.env_steps / state.training_seconds if state.training_seconds else 0.0,
        "best_validation": state.best, "hyperparameters": asdict(config), "resume_env_steps": last_saved,
    }
    if state.csp_metrics is not None:
        summary["csp_metrics"] = state.csp_metrics
    write_json(run_dir / "summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    with cpu_threads(args.threads):
        base = read_resume_config(args.resume) if args.resume else None
        config = config_from_args(args, base)
        state = load_resume_checkpoint(args.resume, config)[1] if args.resume else None
        run_dir = create_run_dir(args.output_dir, "train")
        print(f"Koşu dizini {run_dir}", flush=True)
        with stop_on_sigint() as cancelled:
            summary = run_experiment(
                config, run_dir, state=state, resume_from=args.resume, checkpoint_every=args.checkpoint_every,
                log_every=args.log_every, stop_requested=cancelled,
            )
    if args.plot and summary["stop_reason"] != "interrupted":
        from experiments.plot_dqn import plot_learning_curves

        plot_learning_curves(run_dir)
    return 130 if summary["stop_reason"] == "interrupted" else 0


if __name__ == "__main__":
    raise SystemExit(main())
