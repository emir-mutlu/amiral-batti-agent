"""Public, reproducible CSP feature contracts and solver branch coverage."""

from dataclasses import replace
import json
import os
from random import Random
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")

from amiral_batti.agents.probabilistic import APPROX, EXACT, MONTE_CARLO, ProbabilisticAgent
from amiral_batti.board import Board, Placement, ShotOutcome, ShotResult
from amiral_batti.config import CONFIGS
from amiral_batti.observation import Observation
from amiral_batti.probability import NoConsistentLayoutError
from amiral_batti.rl.csp_features import CSPFeatureProvider, CSPProfile, HybridObservationEncoder, public_observation_key
from amiral_batti.rl.encoder import HYBRID_ENCODER, encode_observation, feature_dimensions
from amiral_batti.rl.network import QNetwork
from amiral_batti.rl.policy import select_action


@pytest.mark.parametrize(("name", "shape"), [("6x6", (186, 36)), ("8x8", (328, 64)), ("10x10", (510, 100))])
def test_hybrid_prefix_mask_shape_and_row_major_suffix(name, shape):
    game = CONFIGS[name]
    obs = Observation(game.size, game.ship_lengths)
    obs.apply(ShotOutcome((1, 2), ShotResult.MISS))
    provider = CSPFeatureProvider(CSPProfile(n_samples=10, min_samples=1, max_search_space=0, use_monte_carlo=False))
    features, mask = HybridObservationEncoder(provider)(obs)
    base, normal_mask = encode_observation(obs)
    method, values = provider.resolve(obs)
    assert method == APPROX
    assert feature_dimensions(name, HYBRID_ENCODER) == shape
    assert (features.numel(), mask.numel()) == shape
    assert features.dtype == torch.float32 and mask.dtype == torch.bool and features.device.type == mask.device.type == "cpu"
    assert torch.equal(base, features[:base.numel()]) and torch.equal(mask, normal_mask)
    torch.testing.assert_close(features[base.numel():], torch.tensor(values))
    assert features[base.numel() + game.size + 2] == 0
    assert not mask[game.size + 2]


def test_exact_monte_carlo_and_approx_use_their_own_semantics(monkeypatch):
    obs = Observation(4, (2,))
    obs.apply(ShotOutcome((1, 1), ShotResult.HIT))
    obs.apply(ShotOutcome((1, 0), ShotResult.MISS))
    exact = CSPFeatureProvider()
    method, values = exact.resolve(obs)
    assert method == EXACT and values[5] == 1.0 and values[4] == 0.0
    assert sum(values) == pytest.approx(2)
    assert exact.last_work.exact_solutions == 3

    sampled_profile = CSPProfile(n_samples=16, min_samples=8, max_search_space=0)
    mc = CSPFeatureProvider(sampled_profile)
    method, values = mc.resolve(obs)
    assert method == MONTE_CARLO and values[5] == 1.0 and values[4] == 0.0
    assert sum(values) == pytest.approx(2)
    assert mc.metrics()["sampler_accepted"] == mc.last_work.monte_carlo_samples == 16

    monkeypatch.setattr("amiral_batti.agents.probabilistic.ConsistentLayoutSampler.probability_map", lambda *_: None)
    approx = CSPFeatureProvider(sampled_profile)
    approx_obs = Observation(4, (3, 2))
    approx_obs.apply(ShotOutcome((1, 1), ShotResult.HIT))
    approx_obs.apply(ShotOutcome((1, 0), ShotResult.MISS))
    method, values = approx.resolve(approx_obs)
    assert method == APPROX
    assert max(values) == 1 and values[4] == 0
    assert approx.last_work.exact_solutions is None and approx.last_work.monte_carlo_samples is None
    assert sum(values) != pytest.approx(5)


def test_explicit_rng_preserves_classic_stream_and_empty_cache_options(monkeypatch):
    monkeypatch.setattr(ProbabilisticAgent, "_empty_board_cache", {})
    agent = ProbabilisticAgent(seed=42, n_samples=16, max_search_space=0)
    obs = Observation(4, (2,))
    first = agent.compute_map(obs)
    assert agent.compute_map(obs) is first
    uncached = agent.compute_map(obs, cache_empty=False)
    assert uncached == first and uncached is not first
    assert first[1].total == 50_000
    first[1].counts[0][0] = -1
    assert agent.compute_map(obs, rng=Random(7))[1].counts[0][0] >= 0
    obs.apply(ShotOutcome((1, 1), ShotResult.HIT))
    before = agent.rng.getstate()
    assert agent.compute_map(obs, rng=Random(7)) == agent.compute_map(obs, rng=Random(7))
    assert agent.rng.getstate() == before
    agent.compute_map(obs)
    assert agent.rng.getstate() != before


def test_proven_inconsistent_observation_raises_instead_of_returning_density():
    obs = Observation(2, (2,))
    for cell in ((0, 0), (0, 1), (1, 0)):
        obs.apply(ShotOutcome(cell, ShotResult.MISS))
    with pytest.raises(NoConsistentLayoutError, match="tutarlı"):
        CSPFeatureProvider().resolve(obs)


def test_cache_is_bounded_isolated_and_matches_uncached_encoding():
    obs = Observation(6, (2,))
    cached = CSPFeatureProvider(empty_cache_size=1)
    encoder = HybridObservationEncoder(cached)
    original, _ = encoder(obs)
    mutated, _ = encoder(obs)
    mutated.fill_(8)
    reference, _ = HybridObservationEncoder(CSPFeatureProvider(empty_cache_size=0))(obs)
    assert torch.equal(original, reference)
    assert torch.equal(encoder(obs)[0], reference)
    assert cached.metrics()["cache_hits"] == 2
    cached.resolve(Observation(6, (3,)))
    assert torch.equal(encoder(obs)[0], reference)
    assert cached.metrics()["solver_calls"] == 3
    assert cached.metrics()["cache_hits"] == 2
    assert CSPFeatureProvider(replace(CSPProfile(), max_search_space=0, use_monte_carlo=False)).resolve(obs)[0] == APPROX


def test_equivalent_public_evidence_hides_actual_placements_and_shot_order():
    first = Board(6, [Placement(0, 0, 3, True), Placement(2, 1, 2, True), Placement(3, 2, 2, True)])
    second = Board(6, [Placement(0, 0, 3, False), Placement(2, 1, 2, True), Placement(4, 1, 2, True)])
    first_obs = Observation.for_board(first)
    second_obs = Observation.for_board(second)
    for board, obs, shots in ((first, first_obs, [(0, 0), (5, 5)]), (second, second_obs, [(5, 5), (0, 0)])):
        for cell in shots:
            obs.apply(board.fire(cell))
    assert first.placements != second.placements
    assert public_observation_key(first_obs) == public_observation_key(second_obs)
    profile = CSPProfile(max_search_space=0, n_samples=32, min_samples=8)
    first_features, first_mask = HybridObservationEncoder(CSPFeatureProvider(profile))(first_obs)
    second_features, second_mask = HybridObservationEncoder(CSPFeatureProvider(profile))(second_obs)
    assert torch.equal(first_features, second_features) and torch.equal(first_mask, second_mask)
    model = QNetwork(186, 36)
    assert select_action(model, first_features, first_mask, epsilon=0, rng=Random(1)) == select_action(
        model, second_features, second_mask, epsilon=0, rng=Random(2),
    )
    before = public_observation_key(first_obs)
    first_obs.apply(first.fire((2, 1)))
    first_obs.apply(first.fire((2, 2)))
    assert first_obs.sunk_ships and public_observation_key(first_obs) != before


def test_candidate_exact_solution_and_sampling_order_across_python_hash_seeds():
    script = '''
from itertools import islice
import json
from random import Random
from amiral_batti.board import ShotOutcome, ShotResult
from amiral_batti.csp import BattleshipCSP, BacktrackingSolver
from amiral_batti.observation import Observation
from amiral_batti.rl.csp_features import CSPFeatureProvider, CSPProfile
from amiral_batti.sampling import ConsistentLayoutSampler

obs = Observation(6, (3, 2, 2))
evidence = [((0, 0), ShotResult.HIT), ((2, 2), ShotResult.HIT), ((5, 4), ShotResult.MISS)]
import os
if os.environ["PYTHONHASHSEED"] == "77":
    evidence.reverse()
for cell, result in evidence:
    obs.apply(ShotOutcome(cell, result))
csp = BattleshipCSP.from_observation(obs)
provider = CSPFeatureProvider(CSPProfile(max_search_space=0, n_samples=24, min_samples=1))
print(json.dumps({
    "domains": [[repr(p) for p in csp.domains[v]] for v in csp.variables],
    "exact_order": [[repr(p) for p in s] for s in islice(BacktrackingSolver(csp).solutions(), 12)],
    "sample_order": ConsistentLayoutSampler(csp, rng=Random(3)).sample_indices(20),
    "map": provider.resolve(obs),
}))
'''
    results = [
        json.loads(subprocess.check_output([sys.executable, "-c", script], env={**os.environ, "PYTHONHASHSEED": seed}))
        for seed in ("11", "77")
    ]
    assert results[0] == results[1]
    assert results[0]["exact_order"] and len(results[0]["sample_order"]) == 20
    assert results[0]["map"][0] == MONTE_CARLO


def test_zero_csp_value_is_legal_and_mask_blocks_high_q_for_shot_cell():
    obs = Observation(6, (2,))
    obs.apply(ShotOutcome((0, 1), ShotResult.MISS))
    class ZeroProvider:
        def resolve(self, observation):
            return APPROX, (0.0,) * (observation.size ** 2)

    features, mask = HybridObservationEncoder(ZeroProvider())(obs)
    model = QNetwork(186, 36)
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        model.layers[-1].bias[1] = 20
        model.layers[-1].bias[2] = 10
    assert features[152] == 0 and mask[2]
    assert select_action(model, features, mask, epsilon=0, rng=Random(0)) == 2
