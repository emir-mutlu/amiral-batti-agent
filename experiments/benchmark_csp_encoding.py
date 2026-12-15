"""Measure CSP encoding of fixed public observations from development games."""

from __future__ import annotations

import argparse
from collections import defaultdict
from math import ceil
from pathlib import Path
from random import Random
import resource
from statistics import median
from time import perf_counter

import torch

from amiral_batti.config import CONFIGS, GameConfig
from amiral_batti.rl.csp_features import CSPFeatureProvider, HybridObservationEncoder, encoder_metadata
from amiral_batti.rl.device import resolve_device
from amiral_batti.rl.encoder import HYBRID_ENCODER, NORMAL_ENCODER, encode_observation, feature_dimensions
from amiral_batti.rl.environment import BattleshipEnv
from amiral_batti.rl.network import QNetwork
from amiral_batti.rl.policy import select_action
from amiral_batti.rl.training import TrainingConfig
from experiments.train_dqn import DEFAULT_OUTPUT, cpu_threads, create_run_dir, write_json


def observation_cases(config: GameConfig, seed: int, boards: int):
    """Collect public fixtures along fixed, policy-independent legal shot paths."""
    env = BattleshipEnv(config)
    stages = (config.num_cells // 5, config.num_cells // 2, 4 * config.num_cells // 5)
    for index in range(boards):
        label = f"csp-benchmark:{config.name}:{seed}:{index}"
        observation, _ = env.reset(seed=label)
        if index == 0:
            yield "empty", observation
        actions = list(range(config.num_cells))
        Random(f"actions:{label}").shuffle(actions)
        for shot, action in enumerate(actions, start=1):
            observation, _, terminated, _, _ = env.step(action)
            if terminated:
                break
            if shot in stages:
                yield ("early", "middle", "late")[stages.index(shot)], observation


def _timing(samples: list[float]) -> dict:
    ordered = sorted(samples)
    return {
        "count": len(samples),
        "p50_ms": median(samples) * 1000,
        "p95_ms": ordered[ceil(0.95 * len(samples)) - 1] * 1000,
        "p99_ms": ordered[ceil(0.99 * len(samples)) - 1] * 1000,
        "max_ms": ordered[-1] * 1000,
    }


@torch.inference_mode()
def _inference_metrics(model: QNetwork, features: torch.Tensor, mask: torch.Tensor, device: torch.device) -> dict:
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    sync()
    started = perf_counter()
    select_action(model, features, mask, epsilon=0.0, rng=Random(0))
    sync()
    policy_seconds = perf_counter() - started
    started = perf_counter()
    device_features = features.unsqueeze(0).to(device)
    sync()
    input_transfer_seconds = perf_counter() - started
    started = perf_counter()
    model(device_features)
    sync()
    return {"policy_seconds": policy_seconds, "input_transfer_seconds": input_transfer_seconds,
            "forward_seconds": perf_counter() - started}


def benchmark_encoding(
    config: GameConfig, *, seed: int, boards: int, repeats: int, inference_device: str | None = None,
) -> dict:
    if min(boards, repeats) <= 0:
        raise ValueError("Tahta ve tekrar sayısı pozitif olmalıdır.")
    rows = []
    cases = list(observation_cases(config, seed, boards))
    device = resolve_device(inference_device) if inference_device is not None else None
    models = {}
    if device is not None:
        widths = TrainingConfig(board_size=config.name, encoder=HYBRID_ENCODER).hidden_sizes
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            for mode in (NORMAL_ENCODER, HYBRID_ENCODER):
                dims = feature_dimensions(config.name, mode)
                model = QNetwork(*dims, hidden_sizes=widths).to(device).eval()
                _inference_metrics(model, torch.zeros(dims[0], dtype=torch.float32, device="cpu"),
                                   torch.ones(dims[1], dtype=torch.bool, device="cpu"), device)
                models[mode] = model
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
    for repeat in range(repeats):
        provider = CSPFeatureProvider()
        hybrid = HybridObservationEncoder(provider)
        for stage, observation in cases:
            for mode in (("cold", "hot") if stage == "empty" else ("uncached",)):
                before = provider.metrics()
                started = perf_counter()
                base, mask = encode_observation(observation)
                normal_seconds = perf_counter() - started
                started = perf_counter()
                features, hybrid_mask = hybrid(observation)
                seconds = perf_counter() - started
                after = provider.metrics()
                work = provider.last_work
                rows.append({
                    "repeat": repeat + 1, "stage": stage, "cache": mode, "shots": observation.num_shots,
                    "active_hits": len(observation.active_hits), "sunk_ships": len(observation.sunk_ships),
                    "normal_features": base.numel(), "hybrid_features": features.numel(),
                    "normal_seconds": normal_seconds, "hybrid_seconds": seconds,
                    "method": work.method if work else None,
                    "search_space": work.search_space if work else None,
                    "exact_solutions": work.exact_solutions if work else None,
                    "monte_carlo_samples": work.monte_carlo_samples if work else None,
                    "solver_seconds": after["solver_seconds"] - before["solver_seconds"],
                    "sampler_attempts": after["sampler_attempts"] - before["sampler_attempts"],
                    "sampler_accepted": after["sampler_accepted"] - before["sampler_accepted"],
                })
                if device is not None:
                    rows[-1]["normal_inference"] = _inference_metrics(models[NORMAL_ENCODER], base, mask, device)
                    rows[-1]["hybrid_inference"] = _inference_metrics(models[HYBRID_ENCODER], features, hybrid_mask, device)
    groups = defaultdict(list)
    for row in rows:
        groups[row["cache"]].append(row)
    solver_groups = defaultdict(list)
    for row in rows:
        if row["method"] is not None:
            solver_groups[row["method"]].append(row["solver_seconds"])
    return {
        "board_size": config.name, "seed": seed, "boards": boards, "repeats": repeats,
        "feature_spec": encoder_metadata(HYBRID_ENCODER), "rows": rows,
        "hybrid_latency_by_cache": {key: _timing([r["hybrid_seconds"] for r in group]) for key, group in groups.items()},
        "solver_latency_by_method": {key: _timing(group) for key, group in solver_groups.items()},
        "inference_device": str(device) if device is not None else None,
        "peak_torch_vram_bytes": torch.cuda.max_memory_allocated(device) if device is not None and device.type == "cuda" else None,
        "max_process_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--board-size", choices=CONFIGS, required=True)
    parser.add_argument("--boards", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--inference-device", choices=("cpu", "cuda"),
                        help="Also profile policy, input transfer and model forward on this device.")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    if min(args.boards, args.repeats, args.threads) <= 0:
        parser.error("boards, repeats ve threads pozitif olmalıdır.")
    with cpu_threads(args.threads):
        result = benchmark_encoding(CONFIGS[args.board_size], seed=args.seed, boards=args.boards, repeats=args.repeats,
                                    inference_device=args.inference_device)
    result["threads"] = args.threads
    output = create_run_dir(args.output_dir, "benchmark-csp") / "encoding.json"
    write_json(output, result)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
