# Masked DQN experiments

## Phase 10 · CSP + Masked DQN

The [hybrid report](hybrid/README.md) compares the released models and a separate matched-seed baseline. With training seed 2026, the hybrid best checkpoint used 0.50 more shots on 6×6, 1.92 fewer on 8×8 and 12.18 fewer on 10×10. These are validation results from one hybrid training seed. [Paired results](hybrid/comparison.csv) · [Validation curves](hybrid/validation.png)

## Phase 08 Masked DQN experiments

These experiments established a reproducible 6×6 Masked DQN training pipeline, measured its CPU and CUDA throughput, and selected training settings through a joint grid and three sequential sweeps. The agent uses a 150→64→64→36 Q-network, an action mask, CPU replay, and a reward of −1 per shot. Model selection maximizes validation completion rate, then minimizes mean shots. Validation uses greedy action selection with epsilon set to zero.

The [run index](run_index.json) maps the published data to the original repository-relative artifact locations. Configurations, summaries, and raw metric CSVs are available for each training run. Existing learning curves are included for the 1,000-episode baseline and 10,000-episode run.

## Phase 08 model comparison

The three board sizes have separate fleets, feature vectors, validation manifests and training budgets. Mean shots describes performance within each board size. The values below summarize the chosen configurations across seeds 2026, 2027 and 2028. The sample SD is computed from the three best-checkpoint means for each board size.

| Board | Network | Learning rate | Epsilon decay | Training steps per seed | Best checkpoints, mean ± sample SD | Released checkpoint |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 6×6 | 150 → 64 → 64 → 36 | 0.0005 | 20,000 | 240,000 | 19.79 ± 0.48 | Seed 2026, 19.39 at 144,000 steps |
| 8×8 | 264 → 128 → 128 → 64 | 0.00025 | 20,000 | 960,000 | 37.41 ± 0.47 | Seed 2027, 37.02 at 744,000 steps |
| 10×10 | 410 → 256 → 256 → 100 | 0.0001 | 80,000 | 960,000 | 67.67 ± 3.82 | Seed 2027, 65.30 at 696,000 steps |

All released checkpoints completed 100% of their board-specific validation games. The configurations share batch size 64, replay capacity 20,000, replay warm-up 512, training every four environment steps, target sync every 500 optimizer updates and gamma 1.0. The 8×8 and 10×10 final runs used four CPU threads. The larger spread on 10×10 reflects seed sensitivity in the observed runs. Model selection used validation. Held-out evaluation remains a Phase 11 milestone. [6×6 model manifest](../../models/masked_dqn/6x6/manifest.json) · [8×8 report](8x8/README.md) · [10×10 report](10x10/README.md) · [10×10 model manifest](../../models/masked_dqn/10x10/manifest.json)

## 8×8 Masked DQN closeout

The selected 128/128 model configuration averaged **37.41 ± 0.47** shots across three best validation checkpoints. Each run used 960,000 environment steps. Seed 2027 produced the lowest individual validation mean of **37.02** shots. The 8×8 report covers the tuning rationale, learning curves, CPU and CUDA measurements, and checkpoint verification. The sections below retain the 6×6 experiments. [8×8 report](8x8/README.md) · [8×8 checkpoint manifest](../../models/masked_dqn/8x8/manifest.json)

## CPU and CUDA smoke training

The [CPU](smoke/cpu/summary.json) and [CUDA](smoke/cuda/summary.json) smoke runs each recorded two episodes, eight environment steps, and five optimizer updates. Both runs used a four-shot cap, so the 0% validation completion rate on two boards is expected. These scores describe capped smoke runs.

## CPU and CUDA benchmark

Each device ran three measured repeats of 8,000 environment steps and 1,873 optimizer updates, following 1,000 separate warm-up steps. Both configurations used four CPU threads and the same hyperparameters and training seed. See the [CPU measurements](benchmark/cpu.json), [CUDA measurements](benchmark/cuda.json), and [comparison CSV](benchmark/comparison.csv).

| Device | Median time (s) | Median environment steps/s | Median optimizer steps/s |
| --- | ---: | ---: | ---: |
| CPU | 5.184 | 1,543.27 | 361.32 |
| NVIDIA GeForce RTX 5070 Laptop GPU | 13.608 | 587.87 | 137.64 |

CPU delivered **2.63× the median environment throughput** on this workload, so the subsequent training experiments used CPU. The environment, encoder, and replay operate on CPU, and CUDA adds device transfers and kernel launches around a small network. The measurements apply to the complete training loop.

## Training baseline and extended run

| Run | Learning rate | Batch size | Environment steps | Best validation episode | Best mean shots | Final mean shots | Best completion |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [1,000-episode baseline](training/baseline-1000-episodes/summary.json) | 0.001 | 64 | 30,027 | 600 | **28.53** | 29.10 | 100% |
| [10,000-episode tuned run](training/tuned-10000-episodes/summary.json) | 0.0005 | 64 | 233,184 | 9,500 | **19.97** | 20.49 | 100% |

The extended run improved the observed best validation score by 8.56 shots, approximately 30.0% relative to the baseline. It used a larger training budget and a different validation cadence. The baseline evaluated every 100 episodes. The extended run evaluated every 500 episodes. The [baseline learning curves](training/baseline-1000-episodes/learning_curves.png) and [extended learning curves](training/tuned-10000-episodes/learning_curves.png) show the full trajectories.

## Joint learning rate and batch size results

Each candidate used training seed 2026, 30,000 environment steps, 7,373 optimizer updates, and validation every 3,000 environment steps. Validation used the same 100 boards in all candidates. Every listed best checkpoint reached 100% completion. The [per-run CSV](tuning/tuning_results.csv) contains the source rankings and run identifiers.

| Grid rank | Learning rate | Batch size | Best validation mean shots |
| ---: | ---: | ---: | ---: |
| 1 | **0.0005** | **64** | **27.42** |
| 2 | 0.001 | 64 | 28.83 |
| 3 | 0.0005 | 32 | 29.11 |
| 4 | 0.001 | 32 | 29.15 |
| 5 | 0.0001 | 32 | 30.01 |
| 6 | 0.0001 | 64 | 30.07 |

## Repeat training and selection

The two leading grid configurations were repeated on two additional training seeds with the same training budget, validation schedule, and validation boards.

| Learning rate | Batch size | Repeat seed | Best validation mean shots |
| ---: | ---: | ---: | ---: |
| 0.0005 | 64 | 2027 | 28.36 |
| 0.0005 | 64 | 2028 | 27.58 |
| 0.001 | 64 | 2027 | 29.25 |
| 0.001 | 64 | 2028 | 27.43 |

| Final rank | Learning rate | Batch size | Training seeds | Mean best shots | Population SD | Sample SD | Mean best shots, repeats only |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 1 | **0.0005** | **64** | 2026, 2027, 2028 | **27.79** | 0.41 | 0.50 | 27.97 |
| 2 | 0.001 | 64 | 2026, 2027, 2028 | 28.50 | 0.78 | 0.95 | 28.34 |

The selected configuration was **learning rate 0.0005 and batch size 64**. The exported tuning checkpoint came from the seed-2026 run and achieved **27.42 mean shots**. The hyperparameter decision used the three-seed aggregate. The [group comparison CSV](tuning/tuning_group_comparison.csv) leaves seed dispersion empty for configurations evaluated on one seed. [Selection metadata](tuning/best_config.json) identifies the representative model.

## Experimental design and interpretation

**Grid search** tests every combination of the listed values. The first grid crossed three learning rates with two batch sizes. **Sequential hyperparameter tuning** then held the selected settings fixed while varying replay capacity, training frequency, and target sync interval in that order. This kept the experiment count manageable. It leaves interactions between those later choices unexplored.

A **training seed** initializes the streams used for model weights, board generation, exploration, and replay sampling. **Repeat training** starts a fresh network, optimizer, and buffer with each additional seed. The best two grid candidates advanced to seeds 2027 and 2028. Final rankings pooled their grid seed 2026 with those repeats. Re-running the same seed across stages served as a control and did not add an independent seed. The **validation manifest** is the ordered list of the same 100 validation boards (base seed 9126). Greedy validation used epsilon 0. Checkpoints were ranked by completion rate first, then by lower mean shots.

The **environment-step budget** counts shots the agent takes during training. **Optimizer steps** count Adam updates using sampled replay batches. One optimizer step can use many transitions, and several environment steps can pass between updates. We used 30,000 environment steps and validation every 3,000 steps for the joint grid, then 240,000 steps and validation every 12,000 steps in each sequential stage.

**Population standard deviation** divides the squared deviations by the number of measured seeds and describes this set of runs. **Sample standard deviation** divides by one less than the number of seeds and is conventionally used to estimate broader variability. We leave both blank for a single seed because cross-seed variability cannot be estimated from it. Neither statistic establishes a reliable population ranking with three seeds.

The hypotheses below explain the comparisons. The recorded runs do not contain a dated preregistration of these hypotheses. The [run-level results](sequential/runs.csv) and [validation curve data](sequential/validation_curves.csv) retain all 31 completed tuning runs, including candidates that ranked lower or did not advance. A lower-ranked run is still evidence about the trade-off under the measured budget.

## 1. Learning rate

**Hypothesis.** A smaller Adam learning rate limits each change to the online Q-network weights and might make updates steadier. It might also need more shots to learn. We varied it to see whether the starting rate of 0.001 was too large for this model and budget.

**Method.** We crossed 0.0001, 0.0005, and 0.001 with batches of 32 and 64. The runs fixed replay capacity at 20,000, training frequency at every four shots, and target sync at 100 optimizer updates. They shared the 6×6 CPU setup, gamma 1.0, the epsilon schedule, and the 512-step replay warm-up. The shortlist was repeated at batch 64.

**Results.** The six grid results and four repeats are above. At batch 64, 0.0005 averaged **27.79** shots across three best checkpoints, compared with **28.50** for 0.001. Population SDs were 0.41 and 0.78. Seed 2028 alone favored 0.001 (27.43 vs. 27.58). The 0.0001 grid candidates finished at 30.01 and 30.07 best shots under this budget.

**Takeaway.** We selected 0.0005 for the stronger aggregate. Both shortlisted settings made 7,373 optimizer updates per run and averaged about 25 training seconds. The evidence favors validation performance in this setup. A longer budget could change how the smallest rate compares.

![Joint learning-rate and batch-size validation curves](sequential/lr-batch.png)

## 2. Batch size

**Hypothesis.** Batch size controls how many replay transitions contribute to each gradient estimate. A batch of 64 might smooth the update, at the cost of twice as many transitions per update as a batch of 32. We tested whether that extra work improved shot efficiency.

**Method.** The joint grid held replay capacity, frequency, target sync, training seed, and evaluation constant for each learning-rate pair. Both batch sizes received 7,373 optimizer updates per grid run. Batch size changes the work per update, so equal update counts do not imply equal compute.

**Results.** At LR 0.0005, batch 64 scored **27.42** versus **29.11** for batch 32, with recorded training times of 23.18 and 22.46 seconds. At LR 0.001 the respective scores were 28.83 and 29.15. At LR 0.0001, batch 32 had a slight edge (30.01 vs. 30.07).

**Takeaway.** We selected 64 as part of the winning pair. The joint curves above show that the batch-size effect depended on the learning rate. Both repeat finalists used batch 64, so we did not estimate the seed variability of batch 32.

## 3. Replay buffer capacity

[Grid and repeat CSV](sequential/replay-capacity/tuning_results.csv) · [Grouped results](sequential/replay-capacity/tuning_summary.json) · [Selected configuration](sequential/replay-capacity/best_config.json)

**Hypothesis.** Replay capacity controls the maximum number of transitions retained before the oldest slots are overwritten. A larger buffer might preserve a wider range of boards and decisions. It could also retain more early-policy experience and requires more CPU memory. We tested whether the larger history paid for its memory cost.

**Method.** We tried 20,000, 50,000, and 100,000 transitions at LR 0.0005 and batch 64. Training frequency remained every four shots and target sync every 100 updates. The grid used seed 2026 and repeated the top two candidates with seeds 2027 and 2028.

**Results.**

| Capacity | Grid best shots | Seeds | Mean best shots ± population SD | Mean training seconds | Estimated replay tensor MiB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 20,000 | 19.90 | 3 | **20.20 ± 0.25** | 202.73 | 23.84 |
| 50,000 | 20.62 | 1 | 20.62 | 206.27 | 59.60 |
| 100,000 | **19.77** | 3 | 20.65 ± 0.63 | 203.08 | 119.21 |

**Takeaway.** The grid-only winner was 100,000. It scored 21.01 and 21.17 on the repeat seeds, while 20,000 scored 20.17 and 20.52. We chose 20,000 for a better three-seed mean and 80% less estimated replay tensor memory. These memory estimates exclude process overhead. Mean training times were close, and 50,000 was observed on one seed.

![Replay capacity validation curves](sequential/replay-capacity.png)

## 4. Training frequency

[Grid and repeat CSV](sequential/training-frequency/tuning_results.csv) · [Grouped results](sequential/training-frequency/tuning_summary.json) · [Selected configuration](sequential/training-frequency/best_config.json)

**Hypothesis.** Training frequency sets the number of environment steps between optimizer updates after warm-up. Updating more often might extract more learning from the same number of shots, but raises compute cost and repeatedly samples the replay history. We tested whether that higher update-to-data ratio paid off.

**Method.** We tested one update every 1, 2, or 4 shots. LR 0.0005, batch 64, capacity 20,000, and target sync 100 optimizer steps remained fixed. All candidates had the same 240,000-shot budget and validation schedule. We repeated the 4- and 2-shot finalists.

**Results.**

| Shots per update | Seeds | Mean best shots ± population SD | Updates per run | Mean training seconds | Mean shots/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 3 | **20.20 ± 0.25** | 59,873 | 204.72 | 1,172.33 |
| 2 | 3 | 21.25 ± 0.46 | 119,745 | 322.28 | 744.75 |
| 1 | 1 | 24.53 | 239,489 | 557.11 | 430.80 |

**Takeaway.** Every four shots achieved the better validation average while taking about 36% less training time than every two. Because target sync remained fixed in optimizer steps, the more frequent configurations also refreshed their target more often in environment-step terms. The test therefore compares complete schedules at equal data budgets. It cannot isolate the effect of update density from target freshness. The 1-shot setting was not repeated.

![Training frequency validation curves](sequential/training-frequency.png)

## 5. Target sync interval

[Grid and repeat CSV](sequential/target-sync/tuning_results.csv) · [Grouped results](sequential/target-sync/tuning_summary.json) · [Selected configuration](sequential/target-sync/best_config.json)

**Hypothesis.** Target sync copies the online Q-network into a separate target network. Holding that target fixed for longer might reduce how quickly Bellman targets move, while an interval that is too long could keep estimates stale. We tested whether changing the copy interval improved validation at a fixed number of optimizer updates.

**Method.** We used intervals of 100, 250, and 500 optimizer steps, with LR 0.0005, batch 64, replay 20,000, and an update every four shots. Every run performed 59,873 optimizer steps. We repeated the 500- and 100-update finalists across seeds 2027 and 2028.

**Results.**

| Sync interval | Seed 2026 | Seed 2027 | Seed 2028 | Mean best shots ± population SD | Mean final validation shots | Mean training seconds |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 20.22 | **20.17** | 20.52 | 20.30 ± 0.15 | **20.79** | 203.21 |
| 250 | 20.41 | — | — | 20.41 | 20.43 | 199.22 |
| 500 | **19.39** | 20.33 | **19.66** | **19.79 ± 0.40** | 20.84 | 208.15 |

**Takeaway.** We selected 500 because its three-seed mean best-validation result is 0.51 shots lower than the 100-step control in the same experiment. The selected individual checkpoint scored **19.39 shots** at episode 5,932 and 144,000 environment steps on seed 2026. It reached 100% completion. The selected configuration's scores were 19.39, 20.33, and 19.66, giving a mean of **19.7933**; its sample SD was 0.48. Interval 100 had the slightly better final validation average and the lower seed SD. Training times near 200 seconds offer limited evidence about the cost of the copy operation itself. Interval 250 was tested on one seed, and selecting the best checkpoint favors a different question from evaluating the final checkpoint.

![Target sync interval validation curves](sequential/target-sync.png)

### Repeated 100-step control

The replay and frequency stages produced matching validation files for the 100-step control, with best scores **19.90 / 20.17 / 20.52** for seeds 2026–2028. The later target-sync experiment reported **20.22 / 20.17 / 20.52**. The 2027 and 2028 validation files and training metrics excluding timing still matched. For seed 2026, the first logged loss difference was at episode 18 and step 604 (0.2598153558 vs. 0.2598153520). The first episode shot-count difference was at episode 295 (33 vs. 36), and the first differing per-board validation results appeared at step 12,000.

For each seed, the three source run configurations match, including the ordered validation manifest, 240,000-step budget, 12,000-step validation cadence, optimizer and exploration settings, CPU device, Python version, and PyTorch build. All three stages record Git revision `d88dff1` and `git_dirty=true`. The current source diff from that commit includes the tuning wrapper changes, while the training core has no tracked difference. A dirty commit label alone does not reconstruct the historical execution source or runtime state. The records establish where the trajectories first differed in the logs. They do not establish a cause. [Control audit](sequential/sync-100-control-audit.json)

![Seed-2026 validation curves for the three identical recorded 100-step controls](sequential/sync-100-control.png)

## Final configuration

| Parameter | Selected value |
| --- | --- |
| Board and device | 6×6, CPU |
| Learning rate and batch size | 0.0005, 64 |
| Replay capacity | 20,000 |
| Training frequency | Every 4 environment steps |
| Target sync interval | 500 optimizer steps |
| Gamma | 1.0 |
| Epsilon | 1.0 to 0.05 over 20,000 decay steps after warm-up |

## Validation, held-out tests, and limitations

- Training, validation, and held-out test seeds occupy separate namespaces. All full training and tuning comparisons above use the same 100 validation boards, with validation seed 9126. The recorded runs contain no held-out evaluation. The held-out test set is reserved for a later assessment after model selection.
- The reported means are selected validation checkpoints. Their scores can benefit from repeated checkpoint selection. Only two settings per tuning stage received three training seeds, and the extended run used a single seed.
- The fixed-step tuning budget ended inside a final episode in each run. The completed-episode count excludes that partial episode, while the environment-step totals include it.
- The hardware comparison covers one 6×6 setup, a small MLP, and three repeats on each device. The recorded run metadata flags a dirty worktree. The recorded Git revision captures the starting commit. It cannot identify every local code change used by the run.

## Checkpoints and follow-up

The [checkpoint inventory](checkpoint_inventory.csv) records exact byte counts for all 43 original local checkpoint files. The three selected inference checkpoints each contain 67,989 bytes. Their source runs, hyperparameters, and SHA-256 hashes are recorded in the model manifest at `models/masked_dqn/6x6/manifest.json`. Resume checkpoints, optimizer and replay state, and other model files remain in local artifacts.

The closeout CPU regression suite passed 312 tests. Two CUDA tests were skipped because the regression environment used the CPU PyTorch wheel. The suite emitted two multiprocessing `fork` deprecation warnings. The CUDA smoke results above come from the recorded experiment.

The planned Masked DQN tuning sequence is complete. Hybrid training is documented above. Held-out evaluation remains open. The selected 6×6 inference checkpoint is [final-best.pt](../../models/masked_dqn/6x6/final-best.pt). It is a byte-for-byte copy of the target-sync winner. The [model manifest](../../models/masked_dqn/6x6/manifest.json) records its source, size, SHA-256 hash, and the CPU inference smoke result. The model finished one internal smoke board with 17 legal, unique shots. This board was used only to check inference plumbing. The earlier checkpoint files and manifest entries are preserved. [Artifact verification](sequential/verification.json)
