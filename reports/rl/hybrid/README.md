# Phase 10 · CSP + Masked DQN

On **10×10**, the hybrid checkpoint averaged **53.45 shots** against **65.63** for the standard model trained with the same seed. It finished 80 of the 100 validation games in fewer shots, tied one and took more shots on 19. The advantage was smaller on 8×8. On 6×6 the standard model had the better best checkpoint.

Each hybrid configuration ran once, with **training seed 2026**. All scores below are validation results. Held-out evaluation remains open.

[Run inventory](runs.csv) · [Paired comparisons](comparison.csv) · [Verification and solver telemetry](verification.json)

## Two ways to compare the checkpoints

**Published models.** This comparison answers how the hybrid checkpoint performed relative to the normal model already available for each board. The published normal models were selected across three training seeds. Positive savings mean fewer shots with the hybrid model.

| Board | Published normal seed | Normal best | Hybrid best | Shots saved | Savings |
| --- | ---: | ---: | ---: | ---: | ---: |
| 6×6 | 2026 | 19.39 | 19.89 | −0.50 | −2.58% |
| 8×8 | 2027 | 37.02 | 35.36 | 1.66 | 4.48% |
| 10×10 | 2027 | 65.30 | 53.45 | 11.85 | 18.15% |

**Matched training seed 2026.** Both agents had the same step budget, training seed, validation boards and evaluation schedule within each size. Best scores use each run’s own selected checkpoint. Final scores use the same end-of-budget step. Savings equal the normal mean minus the hybrid mean, divided by the normal mean for percentages.

| Board | Normal best | Hybrid best | Best savings | Normal final | Hybrid final | Final savings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 6×6 | 19.39 | 19.89 | −2.58% | 20.86 | 20.85 | 0.05% |
| 8×8 | 37.28 | 35.36 | 5.15% | 37.54 | 36.33 | 3.22% |
| 10×10 | 65.63 | 53.45 | 18.56% | 65.63 | 54.30 | 17.26% |

The 6×6 endpoints differed by just one shot across all 100 games. On 8×8, the hybrid best checkpoint saved 1.92 shots per game, falling to 1.21 at the endpoint. On 10×10, the gap remained 11.33 shots at the endpoint.

![Validation means over all recorded steps and detail of the second half](validation.png)

[Validation data](validation-curves.csv). The upper panels show every validation round. The lower panels enlarge the second half. The dashed reference on the two larger boards follows the published normal model’s training run.

## Method and computational cost

The extra CSP channel uses only public observations. It adds one feature per cell while keeping the legal action mask, reward of −1 per shot and masked Bellman update unchanged. Each agent used Adam, batch size 64, replay capacity 20,000, warm-up 512, one update every four shots, target synchronization every 500 updates and gamma 1. Exploration decayed from 1 to 0.05.

| Board | Input normal → hybrid | Hidden layers | Learning rate | Decay steps | Validation interval |
| --- | --- | --- | ---: | ---: | ---: |
| 6×6 | 150 → 186 | 64/64 | 0.0005 | 20,000 | 12,000 |
| 8×8 | 264 → 328 | 128/128 | 0.00025 | 20,000 | 24,000 |
| 10×10 | 410 → 510 | 256/256 | 0.0001 | 80,000 | 24,000 |

Every validation round used greedy play on the same ordered 100 boards per size from validation seed 9126. Selection prioritized completion and then lower mean shots. **All runs achieved 100% completion at every recorded validation**, including the best and final checkpoints. Times are logged CPU seconds. The 6×6 normal run did not record its thread count. All other runs recorded four threads.

| Board | Agent | Seed | Best step | Best / final shots | Env steps | Adam updates | Training s | Validation s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6×6 | Normal | 2026 | 144,000 | 19.39 / 20.86 | 240,000 | 59,873 | 212.4 | 10.8 |
| 6×6 | Hybrid | 2026 | 132,000 | 19.89 / 20.85 | 240,000 | 59,873 | 4,327.5 | 742.8 |
| 8×8 | Normal | 2026 | 648,000 | 37.28 / 37.54 | 960,000 | 239,873 | 673.4 | 17.4 |
| 8×8 | Normal | 2027 | 744,000 | 37.02 / 38.96 | 960,000 | 239,873 | 660.7 | 17.2 |
| 8×8 | Hybrid | 2026 | 936,000 | 35.36 / 36.33 | 960,000 | 239,873 | 9,942.7 | 1,444.0 |
| 10×10 | Normal | 2026 | 960,000 | 65.63 / 65.63 | 960,000 | 239,873 | 1,001.6 | 36.4 |
| 10×10 | Normal | 2027 | 696,000 | 65.30 / 65.73 | 960,000 | 239,873 | 1,016.8 | 36.5 |
| 10×10 | Hybrid | 2026 | 912,000 | 53.45 / 54.30 | 960,000 | 239,873 | 9,803.0 | 2,245.2 |

The hybrid solver accounted for roughly 95%, 90% and 85% of training time in increasing board size. The reference profile uses exact enumeration for eligible searches, targets 1,000 Monte Carlo samples otherwise and raises the sampling target to 50,000 for empty boards. Independent density is a fallback. It appeared three times in 10×10 training and never during validation. Timing comparisons span different source revisions and working trees. The [short CPU trials](../benchmark/hybrid-cpu.csv) provide a separate controlled throughput measurement.

![Mean training shot counts and loss by environment step](training.png)

[Training data](training-curves.csv). Each point averages completed episodes by end step in 3,000-step bins on 6×6 and 12,000-step bins on larger boards. Loss averages logged episode means with updates. Reward is the negative shot count. A partial last episode contributes to the step budget only.

## Verification and interpretation

We checked episode counts, rewards, step totals, optimizer schedules and every ordered validation manifest. We recomputed checkpoint selection from per-game logs and matched the recorded metadata. All eight distinct best checkpoints loaded on CPU, completed a separate smoke game with legal, unique actions and reproduced the recorded shot counts and termination flags on all 800 validation replays. The three hybrid files match their source checkpoints byte for byte. Each manifest records the SHA-256 digest, original run, schema, feature profile, training settings and smoke result.

| Board | Hybrid weights | Manifest | Bytes | Smoke shots |
| --- | --- | --- | ---: | ---: |
| 6×6 | [Checkpoint](../../../models/hybrid_dqn/6x6/final-best.pt) | [Metadata](../../../models/hybrid_dqn/6x6/manifest.json) | 77,717 | 21 |
| 8×8 | [Checkpoint](../../../models/hybrid_dqn/8x8/final-best.pt) | [Metadata](../../../models/hybrid_dqn/8x8/manifest.json) | 271,381 | 32 |
| 10×10 | [Checkpoint](../../../models/hybrid_dqn/10x10/final-best.pt) | [Metadata](../../../models/hybrid_dqn/10x10/manifest.json) | 893,077 | 47 |

A probability map might help narrow the search on larger boards. Adding features also changes the first layer, its initialization and the trajectories generated during training. One hybrid seed cannot isolate those effects or estimate variation across training seeds. Repeated checkpoint selection can favor the validation boards. Replaying them checks reproducibility. Generalization requires independent evaluation.
