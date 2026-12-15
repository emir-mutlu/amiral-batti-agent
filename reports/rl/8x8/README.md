# 8×8 Masked DQN experiments

The selected configuration achieved **37.41 ± 0.47 mean shots** across three training seeds, using each seed’s best validation checkpoint. The dispersion is the sample standard deviation across three seed-level scores. Seed 2027 produced the lowest individual validation mean, **37.02**, and is the source of the released final checkpoint. The three end-of-budget checkpoints averaged **38.28 ± 0.71** validation shots. All six checkpoints achieved 100% completion on their validation boards. [Seed results and manifest](multi-seed.json) · [Released checkpoint manifest](../../../models/masked_dqn/8x8/manifest.json)

## Method

The 8×8 agent uses 264 observation features, 64 masked actions, CPU replay, and a reward of −1 per shot. Selection prioritizes completion and then minimizes mean shots. Each validation pass uses the same 100 boards from validation seed 9126 and a greedy policy with epsilon zero. The tuning runs use seed 2026 and evaluate every 24,000 environment steps. Each short run completes 480,000 steps and 119,873 optimizer updates. The three final runs evaluate on the same interval and complete 960,000 steps and 239,873 updates each. All score comparisons below are validation results. [Run inventory](runs.csv) · [Validation curves data](validation-curves.csv)

The historical 64/64 reference reached **44.58 best** and **45.59 at its last recorded validation**. It evaluated every 500 episodes, with the last validation at 469,748 steps. The architecture grid reran 64/64 with step-based validation to give the width sweep a common measurement schedule.

## Architecture

**Hypothesis and method.** The baseline curve improved more slowly after roughly 250,000 steps. Wider hidden layers might help the Q-network represent more patterns in the shot history. The grid held learning rate at 0.0005, batch size at 64 and epsilon decay at 20,000 steps and used the same budget, training seed and validation boards for all widths.

| Hidden layers | Learnable parameters | Best mean shots | Final mean shots | Training time (s) |
| --- | ---: | ---: | ---: | ---: |
| 64/64 | 25,280 | 44.14 | 45.04 | 524.57 |
| **128/128** | **58,688** | **41.73** | **44.72** | 593.01 |
| 256/256 | 150,080 | 44.05 | 46.79 | 721.29 |

**Decision.** The 128/128 network had the lowest best and final means in this grid. It took about 13% more training time than 64/64. The 256/256 network increased parameter count and runtime further while scoring worse than 128/128. This supports the selected width under the tested settings. The single seed leaves the cause of the original slowdown unresolved.

## Learning rate

**Hypothesis and method.** Learning rate controls the size of the Adam updates. A smaller value might reduce changes to the estimated Q values between validations, while a very small value might improve too slowly over the fixed budget. Width stayed at 128/128, batch at 64 and epsilon decay at 20,000.

| Learning rate | Best mean shots | Final mean shots |
| --- | ---: | ---: |
| 0.0005 | 41.73 | 44.72 |
| **0.00025** | **38.06** | **38.82** |
| 0.0001 | 40.26 | 40.81 |
| 0.00005 | 45.05 | 46.41 |

**Decision.** The 0.00025 setting led on both validation scores. Its best mean improved on 0.0005 by 3.67 shots and the two lower rates by 2.20 and 6.99 shots. The sweep measures performance over 480,000 steps. The underlying mechanism and the ordering under longer budgets or other seeds remain open.

## Epsilon decay

**Hypothesis and method.** Extending the decay keeps random legal exploration active for longer, which might diversify replay on a larger board. It also leaves fewer steps near the minimum epsilon within the same budget. Each row holds learning rate fixed and compares three decay schedules with epsilon 1.0→0.05, batch 64 and width 128/128. The entries show best / final mean shots.

| Learning rate | 20,000 steps | 80,000 steps | 160,000 steps |
| --- | ---: | ---: | ---: |
| 0.0005 | **41.73 / 44.72** | 42.51 / 45.59 | 44.14 / 45.42 |
| 0.00025 | **38.06 / 38.82** | 38.48 / **38.48** | 39.29 / 39.29 |

**Decision.** The 20,000-step schedule yielded the lowest best mean at both learning rates. At 0.00025, the 80,000-step schedule finished 0.34 shots better. This is an example of checkpoint selection and end-of-budget scoring producing different rankings. The reason for the performance difference was not isolated.

## Batch size

**Hypothesis and method.** Sampling more transitions per Adam update might reduce gradient variability and improve device utilization. It also increases work per update. The candidates used a 480,000-step budget with 128/128, LR 0.00025 and decay 20,000. Batch 64 is the historical pre-optimization reference. Batches 128 and 256 used the optimized code and four explicit CPU threads.

| Batch size | Runtime generation | Best mean shots | Final mean shots | Training time (s) |
| --- | --- | ---: | ---: | ---: |
| 64 | Pre-optimization reference | **38.06** | **38.82** | 492.63 |
| 128 | Post-optimization | 39.04 | 39.04 | 365.96 |
| 256 | Post-optimization | 40.12 | 40.77 | 428.92 |

**Decision.** Batch 128 led the two new tuning runs. Batch 64 retained the lowest historical score and gave the highest 8×8 throughput on both devices in the matched post-optimization benchmark. The seed-2026 extended batch-64 run provides a same-version check over its first 480,000 steps. Its best score through that point was 38.84 and its score at 480,000 was 39.31. That best score is 0.20 shots below batch 128’s, while batch 128 finished 0.27 shots lower. These small, single-seed differences support treating 64 as a practical choice rather than a general optimum. Thread counts for early runs are absent from the metadata, and old and new training times include the effect of the implementation change.

![Validation curves for architecture, learning rate, epsilon decay, and batch size](tuning-validation.png)

## Extended training and multi-seed results

**Hypothesis and method.** The earlier curves were still fluctuating near 480,000 steps. Doubling the budget tested whether continued updating with the chosen settings could yield a better validation checkpoint. Running three independent seeds tested sensitivity to initialization, the training board sequence, policy exploration, and replay sampling. All other settings, including the validation manifest, were fixed.

| Seed | Best mean shots | Best checkpoint step | Final mean shots | Completed episodes | Training (s) | Validation (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2026 | 37.28 | 648,000 | **37.54** | 23,006 | 673.36 | 17.42 |
| **2027** | **37.02** | 744,000 | 38.96 | 23,124 | 660.69 | 17.20 |
| 2028 | 37.93 | 792,000 | 38.34 | 23,164 | 669.77 | 17.35 |
| Mean ± sample SD | **37.41 ± 0.47** | | **38.28 ± 0.71** | | | |

All three seeds reached their best after 480,000 steps. Seed 2026 improved from 38.84 within the first half of the same run to 37.28 over the full budget. More steps also meant more opportunities to select a checkpoint, so the last validation column shows performance at a fixed endpoint. Seed 2027 gave the best individual validation checkpoint, while seed 2026 gave the lowest final score. They answer different questions about checkpoint choice and end-of-training behavior.

| Setting | Selected value |
| --- | --- |
| Network | 264 → 128 → 128 → 64 |
| Learning rate / batch size | 0.00025 / 64 |
| Replay capacity / warm-up | 20,000 / 512 environment steps |
| Training frequency / target sync | Every 4 environment steps / every 500 optimizer updates |
| Gamma / epsilon | 1.0 / 1.0 → 0.05 over 20,000 environment steps after warm-up |
| Budget / device | 960,000 environment steps / CPU, 4 PyTorch threads |

Training plots aggregate completed episodes in 12,000-step bins using each episode’s end step. Loss is the mean of reported episode means and epsilon is the value at the end of each bin. Reward is the negative shot count under the training reward function. Validation curves plot complete evaluations. Dots in the zoom panel mark the selected checkpoint for each seed. [Training plot data](training-curves.csv)

![Training shot count, reward, loss and epsilon across three seeds](multi-seed-training.png)

![Full validation curves and second-half checkpoints across three seeds](multi-seed-validation.png)

## Performance optimization

The optimization caches board geometry and the empty observation template, copies observation containers directly, uses indexed replay tensor reads, and transfers only the batch data needed by the CUDA update. The masked Bellman equation, action selection rule, optimizer, reward and measured step budgets were preserved.

The separate before/after comparison used 10×10, 128/128, batch 64 and the **CPU-only** PyTorch 2.12.1 build. With one thread, the 3,000-step profile measured the encoder at 863.7 → 69.6 ms, environment step at 128.7 → 42.0 ms, replay push at 132.8 → 62.8 ms, and sampling at 105.2 → 74.2 ms. The optimizer update covered about 75% of the optimized profile. The profiler records nested timings and these values should be read individually. The uninstrumented benchmark used three 8,000-step repeats per thread count.

| CPU threads | Before steps/s | After steps/s | Reduction in median time |
| ---: | ---: | ---: | ---: |
| 1 | 857 | 1,482 | 42.2% |
| 2 | 954 | 1,458 | 34.5% |
| **4** | **991** | **1,651** | **40.0%** |
| 8 | 877 | 1,379 | 36.4% |

For each thread count the compared final repeat matched on the SHA-256 digest of training state, including network weights, optimizer, replay and RNG state. The same 20 validation boards also produced identical results before and after optimization. This comparison pairs runs with the same thread count. [Profile, repeat timings and equivalence evidence](cpu-optimization.json)

## Post-optimization CPU and CUDA benchmark

These runs used PyTorch 2.12.1+cu130, an RTX 5070 Laptop GPU for CUDA, and four PyTorch CPU threads. Each config used 1,000 warm-up steps, then three fresh 8,000-step repeats with 1,873 updates each. The seed was 2026, learning rate 0.00025 and target sync 500. Medians exclude validation, checkpoint writes and model setup.

| Board / batch | CPU time (s) | CUDA time (s) | CPU steps/s | CUDA steps/s | CPU / CUDA updates/s | CPU / CUDA RSS (MiB) | CUDA VRAM (MiB) | CPU speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8×8 / 64 | 4.84 | 9.10 | 1,652.6 | 879.1 | 386.9 / 205.8 | 699.9 / 1,736.9 | 65.4 | 1.88× |
| 8×8 / 128 | 5.64 | 11.30 | 1,419.5 | 708.0 | 332.3 / 165.8 | 701.1 / 1,736.2 | 65.5 | 2.01× |
| 8×8 / 256 | 6.80 | 10.54 | 1,176.6 | 758.8 | 275.5 / 177.7 | 703.3 / 1,736.9 | 65.8 | 1.55× |
| 10×10 / 64 | 5.09 | 8.06 | 1,571.1 | 992.6 | 367.8 / 232.4 | 718.8 / 1,763.1 | 66.0 | 1.58× |

CPU led all four post-optimization pairs. Batch 64 gave the highest 8×8 speed on both devices. RSS is the peak process resident size and VRAM is peak allocated PyTorch CUDA tensor memory.

Earlier same-shape batch-64 benchmarks recorded about 1,164 CPU and 538 CUDA steps/s for 8×8, and 985 CPU and 465 CUDA steps/s for 10×10. Those runs used learning rate 0.0005. They provide historical context. The controlled CPU comparison above is the estimate of implementation speedup under matched settings. The post-optimization sweep crossed a commit boundary while the benchmark code was being committed. Its first two pairs report a dirty worktree over the earlier HEAD, and its last two pairs report the committed revision. Each CPU/CUDA pair shares its recorded revision and configuration. [Raw device benchmark records](device-benchmarks.json)

## Checkpoint verification and limits

All three published weights were loaded into the 264 → 128 → 128 → 64 Q-network on CPU. Each produced 64 finite Q values and completed a game through the classic agent adapter on the same separate smoke board in 38, 35, and 40 unique legal shots for seeds 2026, 2027, and 2028. A replay of the 100 validation boards reproduced all three selected checkpoint scores and completion rates. The manifest contains the source path, configuration, file size and SHA-256 for each release. [Model manifest](../../../models/masked_dqn/8x8/manifest.json)

Validation guided hyperparameter and checkpoint selection. The 100 validation boards were reused between runs, and choosing the best checkpoint tends to favor a high point on that manifest. Earlier sweeps used a single seed and the three final seeds repeat one configuration. The sample standard deviation measures variation across those three selected scores. Held-out evaluation is reserved for Phase 11. No held-out results are reported here.
