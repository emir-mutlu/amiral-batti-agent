"""Deterministic CSP features and per-run measurements for masked DQN."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import isfinite
from random import Random
from time import perf_counter

import torch

from ..agents.probabilistic import (
    APPROX, EXACT, MONTE_CARLO, DEFAULT_SAMPLES, EMPTY_BOARD_SAMPLES, HIT_WEIGHT, ProbabilisticAgent,
)
from ..observation import Observation
from ..sampling import DEFAULT_ATTEMPTS_PER_SAMPLE, DEFAULT_MAX_COVERS
from .encoder import ENCODERS, HYBRID_ENCODER, encode_observation


@dataclass(frozen=True)
class CSPProfile:
    """The initial hybrid profile keeps the classic solver's budgets."""

    seed: int = 0
    n_samples: int = DEFAULT_SAMPLES
    min_samples: int = 100
    max_search_space: int = 400_000
    max_solutions: int = 200_000
    use_monte_carlo: bool = True

    def __post_init__(self) -> None:
        positive = (self.n_samples, self.min_samples, self.max_solutions)
        nonnegative = (self.seed, self.max_search_space)
        if (any(type(v) is not int or v <= 0 for v in positive)
                or any(type(v) is not int or v < 0 for v in nonnegative)
                or self.min_samples > self.n_samples or type(self.use_monte_carlo) is not bool):
            raise ValueError("CSP örnekleme profili geçersiz.")


DEFAULT_PROFILE = CSPProfile()
METHODS = (EXACT, MONTE_CARLO, APPROX)


def encoder_metadata(encoder: str, profile: CSPProfile = DEFAULT_PROFILE) -> dict:
    """Describe the feature contract persisted by training and checkpoints."""
    if encoder not in ENCODERS:
        raise ValueError(f"Bilinmeyen encoder: {encoder!r}")
    if encoder != HYBRID_ENCODER:
        return {"name": encoder}
    return {
        "name": encoder,
        "rng": "public-observation-json-sha256-v1",
        "csp": {
            **asdict(profile),
            "empty_board_samples": max(EMPTY_BOARD_SAMPLES, profile.n_samples),
            "attempts_per_sample": DEFAULT_ATTEMPTS_PER_SAMPLE,
            "max_covers": DEFAULT_MAX_COVERS,
            "hit_weight": HIT_WEIGHT,
            "method_order": list(METHODS),
        },
    }


def _canonical_bytes(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def public_observation_key(observation: Observation) -> tuple:
    """Key by public evidence, regardless of shot order or set iteration order."""
    return (
        observation.size,
        observation.ship_lengths,
        tuple(sorted(observation.misses)),
        tuple(sorted(observation.hits)),
        tuple(sorted((p.row, p.col, p.length, p.horizontal) for p in observation.sunk_ships)),
    )


@dataclass
class CSPMetrics:
    requests: int = 0
    cache_hits: int = 0
    terminal_skips: int = 0
    sampler_attempts: int = 0
    sampler_accepted: int = 0


@dataclass(frozen=True)
class CSPWork:
    method: str
    search_space: int | None
    exact_solutions: int | None
    monte_carlo_samples: int | None


class CSPFeatureProvider:
    """Resolve public maps with isolated RNG and a bounded empty-board cache."""

    def __init__(self, profile: CSPProfile = DEFAULT_PROFILE, *, empty_cache_size: int = 8):
        if type(empty_cache_size) is not int or empty_cache_size < 0:
            raise ValueError("CSP cache kapasitesi negatif olmayan tam sayı olmalıdır.")
        self._profile_key = _canonical_bytes(encoder_metadata(HYBRID_ENCODER, profile))
        self._resolver = ProbabilisticAgent(
            seed=profile.seed, n_samples=profile.n_samples, min_samples=profile.min_samples,
            max_search_space=profile.max_search_space, max_solutions=profile.max_solutions,
            use_monte_carlo=profile.use_monte_carlo,
        )
        self._cache_size = empty_cache_size
        self._empty: OrderedDict[tuple, tuple[str, tuple[float, ...]]] = OrderedDict()
        self._metrics = CSPMetrics()
        self._calls = dict.fromkeys(METHODS, 0)
        self._seconds = dict.fromkeys(METHODS, 0.0)
        self._max_seconds = dict.fromkeys(METHODS, 0.0)
        self.last_work: CSPWork | None = None

    def resolve(self, observation: Observation) -> tuple[str, tuple[float, ...]]:
        """Return a final method and row-major values without exposing mutable maps."""
        self._metrics.requests += 1
        self.last_work = None
        if observation.done:
            self._metrics.terminal_skips += 1
            return "terminal", (0.0,) * (observation.size ** 2)

        empty = observation.num_shots == 0
        public_key = public_observation_key(observation)
        # Each cache instance belongs to exactly one immutable profile.
        if empty and public_key in self._empty:
            self._metrics.cache_hits += 1
            self._empty.move_to_end(public_key)
            return self._empty[public_key]

        seed = int.from_bytes(sha256(self._profile_key + _canonical_bytes(public_key)).digest(), "big")
        self._resolver.last_sampler_stats = None
        started = perf_counter()
        method, pmap = self._resolver.compute_map(observation, rng=Random(seed), cache_empty=False)
        elapsed = perf_counter() - started
        grid = pmap.grid()
        size = observation.size
        if pmap.board_size != size or len(grid) != size or any(len(row) != size for row in grid):
            raise ValueError("CSP haritasının boyutları gözlemle eşleşmiyor.")
        values = tuple(value for row in grid for value in row)
        if any(not isfinite(value) or not 0.0 <= value <= 1.0 for value in values):
            raise ValueError("CSP harita değerleri sonlu ve [0, 1] aralığında olmalıdır.")

        self._calls[method] += 1
        self._seconds[method] += elapsed
        self._max_seconds[method] = max(self._max_seconds[method], elapsed)
        if (stats := self._resolver.last_sampler_stats) is not None:
            self._metrics.sampler_attempts += stats.attempts
            self._metrics.sampler_accepted += stats.accepted
        self.last_work = CSPWork(method, self._resolver.last_search_space, pmap.total if method == EXACT else None,
                                 pmap.total if method == MONTE_CARLO else None)
        result = method, values
        if empty and self._cache_size:
            self._empty[public_key] = result
            if len(self._empty) > self._cache_size:
                self._empty.popitem(last=False)
        return result

    def metrics(self) -> dict:
        calls = sum(self._calls.values())
        requests = self._metrics.requests - self._metrics.terminal_skips
        return {
            **asdict(self._metrics),
            "cache_capacity": self._cache_size,
            "cache_hit_rate": self._metrics.cache_hits / requests if requests else 0.0,
            "solver_calls": calls,
            "method_counts": self._calls.copy(),
            "method_rates": {key: count / calls if calls else 0.0 for key, count in self._calls.items()},
            "method_seconds": self._seconds.copy(),
            "method_max_seconds": self._max_seconds.copy(),
            "solver_seconds": sum(self._seconds.values()),
        }


class HybridObservationEncoder:
    def __init__(self, provider: CSPFeatureProvider | None = None):
        self.provider = CSPFeatureProvider() if provider is None else provider

    def __call__(self, observation: Observation) -> tuple[torch.Tensor, torch.Tensor]:
        features, mask, _ = self.encode_with_method(observation)
        return features, mask

    def encode_with_method(self, observation: Observation) -> tuple[torch.Tensor, torch.Tensor, str]:
        """Expose the method from the same provider call that builds the feature tensor."""
        base, mask = encode_observation(observation)
        method, values = self.provider.resolve(observation)
        csp = torch.tensor(values, dtype=torch.float32, device="cpu")
        return torch.cat((base, csp)), mask, method
