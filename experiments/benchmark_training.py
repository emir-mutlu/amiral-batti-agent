"""Measure the same DQN loop with a fixed environment-step budget."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import resource
from statistics import median
import subprocess
from time import perf_counter

import torch

from amiral_batti.config import CONFIGS
from amiral_batti.rl.encoder import HYBRID_ENCODER
from amiral_batti.rl.training import TrainingConfig, create_training_state, run_training
from experiments.train_dqn import DEFAULT_OUTPUT, add_encoder_argument, cpu_threads, create_run_dir, run_metadata, write_json


def benchmark_device(config: TrainingConfig, *, repeats: int, warmup_steps: int, threads: int) -> dict:
    if config.device not in ("cpu", "cuda") or config.max_env_steps is None:
        raise ValueError("Benchmark için açık cpu/cuda seçimi ve environment step bütçesi gerekir.")
    if min(repeats, threads) <= 0 or warmup_steps < 0:
        raise ValueError("Tekrar, thread veya ısınma bütçesi geçersiz.")
    with cpu_threads(threads):
        return _measure(config, repeats=repeats, warmup_steps=warmup_steps, threads=threads)


def _measure(config: TrainingConfig, *, repeats: int, warmup_steps: int, threads: int) -> dict:
    config = replace(config, episodes=config.max_env_steps)
    if warmup_steps:
        warmup = replace(config, episodes=warmup_steps, max_env_steps=warmup_steps)
        run_training(warmup, validate=False)
    rows = []
    for _ in range(repeats):
        state = create_training_state(config)
        device = state.trainer.device
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        started = perf_counter()
        run_training(config, state, validate=False)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds = perf_counter() - started
        if state.env_steps != config.max_env_steps:
            raise RuntimeError("Benchmark koşusu eşit environment step bütçesini tamamlamadı.")
        rows.append({
            "seconds": seconds, "env_steps": state.env_steps, "optimizer_steps": state.optimizer_steps,
            "episodes": state.episodes, "steps_per_second": state.env_steps / seconds,
            "optimizer_steps_per_second": state.optimizer_steps / seconds,
            "max_process_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "peak_torch_vram_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        })
        if config.encoder == HYBRID_ENCODER:
            rows[-1]["csp_metrics"] = state.csp_metrics
    result = run_metadata(config, state)
    if device.type == "cuda":
        result["gpu_name"] = torch.cuda.get_device_name(device)
        try:
            query = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,driver_version,temperature.gpu,power.draw", "--format=csv"],
                capture_output=True, text=True, check=False, timeout=5,
            )
            result["gpu_telemetry_at_end"] = query.stdout.strip() if query.returncode == 0 else None
        except (OSError, subprocess.TimeoutExpired):
            result["gpu_telemetry_at_end"] = None
    return {
        **result, "threads": threads, "warmup_env_steps": warmup_steps, "repeats": rows,
        "median_seconds": median(row["seconds"] for row in rows),
        "median_steps_per_second": median(row["steps_per_second"] for row in rows),
        "median_optimizer_steps_per_second": median(row["optimizer_steps_per_second"] for row in rows),
        "max_process_rss_kib": max(row["max_process_rss_kib"] for row in rows),
        "peak_torch_vram_bytes": max((row["peak_torch_vram_bytes"] for row in rows
                                      if row["peak_torch_vram_bytes"] is not None), default=None),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = TrainingConfig()
    add_encoder_argument(parser)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--board-size", choices=CONFIGS, default="6x6")
    parser.add_argument("--hidden-sizes", nargs=2, type=int, metavar=("FIRST", "SECOND"))
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--target-sync-interval", type=int, default=defaults.target_sync_interval)
    parser.add_argument("--env-steps", type=int, default=8000)
    parser.add_argument("--warmup-env-steps", type=int, default=768)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    config = TrainingConfig(board_size=args.board_size, device=args.device, max_env_steps=args.env_steps,
                            seed=args.seed, hidden_sizes=args.hidden_sizes, learning_rate=args.learning_rate,
                            target_sync_interval=args.target_sync_interval, batch_size=args.batch_size,
                            encoder=getattr(args, "encoder", defaults.encoder))
    result = benchmark_device(config, repeats=args.repeats, warmup_steps=args.warmup_env_steps, threads=args.threads)
    output = create_run_dir(args.output_dir, f"benchmark-{args.device}") / "benchmark.json"
    write_json(output, result)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
