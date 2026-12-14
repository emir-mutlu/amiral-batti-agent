# Phase 08 Masked DQN experiments

These experiments established a reproducible 6×6 Masked DQN training pipeline, measured its CPU and CUDA throughput, and selected a learning rate and batch size for a longer run. The agent uses a 150→64→64→36 Q-network, an action mask, CPU replay, and a reward of −1 per shot. Model selection maximizes validation completion rate, then minimizes mean shots. Validation uses greedy action selection with epsilon set to zero.

The [run index](run_index.json) maps the published data to the original repository-relative artifact locations. Configurations, summaries, and raw metric CSVs are available for each training run. Existing learning curves are included for the 1,000-episode baseline and 10,000-episode run.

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

The extended run improved the observed best validation score by 8.56 shots, approximately 30.0% relative to the baseline. It used a larger training budget and a different validation cadence. The baseline evaluated every 100 episodes; the extended run evaluated every 500 episodes. The [baseline learning curves](training/baseline-1000-episodes/learning_curves.png) and [extended learning curves](training/tuned-10000-episodes/learning_curves.png) show the full trajectories.

## Learning rate and batch size grid search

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

## Validation, held-out tests, and limitations

- Training, validation, and held-out test seeds occupy separate namespaces. All comparisons above use the same 100 validation boards, with validation seed 9126. The recorded runs contain no held-out evaluation. The held-out test set is reserved for a later assessment after model selection.
- The reported means are selected validation checkpoints. Their scores can benefit from repeated checkpoint selection. Only two settings received three training seeds, and the extended run used a single seed.
- The fixed-step tuning budget ended inside a final episode in each run. The completed-episode count excludes that partial episode, while the environment-step totals include it.
- The hardware comparison covers one 6×6 setup, a small MLP, and three repeats on each device. The recorded run metadata flags a dirty worktree. The recorded Git revision captures the starting commit; it cannot identify every local code change used by the run.

## Checkpoints and follow-up

The [checkpoint inventory](checkpoint_inventory.csv) records exact byte counts for all 43 original local checkpoint files. The three selected inference checkpoints each contain 67,989 bytes. Their source runs, hyperparameters, and SHA-256 hashes are recorded in the model manifest at `models/masked_dqn/6x6/manifest.json`. Resume checkpoints, optimizer and replay state, and other model files remain in local artifacts.

The CPU regression suite passed 308 tests. Two CUDA tests were skipped because the regression environment used the CPU PyTorch wheel. The suite emitted two multiprocessing `fork` deprecation warnings. The CUDA smoke results above come from the recorded experiment.

Replay buffer capacity and training frequency are the next planned tuning experiments. Target sync interval tuning has not started. CSP + Masked DQN integration and the comprehensive held-out comparison are still pending.
