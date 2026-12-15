# 10×10 Masked DQN experiments

The selected 256/256 configuration achieved **67.67 ± 3.82 mean shots** across three best validation checkpoints. The dispersion is the sample standard deviation across training seeds. Seed 2027 produced the lowest individual mean, **65.30 shots** at 696,000 environment steps, and supplies the released final model. Each seed's best and end-of-budget checkpoints achieved 100% completion on validation. [Multi-seed results](multi-seed.json) · [Released checkpoints](../../../models/masked_dqn/10x10/manifest.json)

## How the 10×10 model improved

We started with the 128/128 network selected for 8×8. On 10×10 it needed **71.73 shots** per validation game at its best checkpoint. Widening the network to 256/256 brought that figure to **70.06**. Reducing the learning rate to 0.0001 brought it to **67.64**. Extending exploration from 20,000 to 80,000 decay steps brought it to **65.63**.

Across these four [training runs](runs.csv), we kept seed 2026, the 960,000-step budget and the 100 validation boards fixed. The last configuration used **6.10 fewer shots per game (8.5%)** than the starting configuration. Repeating the selected settings across three seeds gave a mean of **67.67 shots**. All figures in this comparison come from the standard Masked DQN.

## Experimental method

We cross-checked eight completed training runs across six tuning directories against their configuration, training metrics, per-board validation logs, tuning summaries and best-checkpoint metadata. Every run used the same ordered manifest of 100 boards from validation seed 9126, evaluated with greedy masked action selection every 24,000 steps. Each run used 960,000 environment steps and 239,873 Adam updates on CPU with four PyTorch threads. The recorded source revision is the same for all eight runs. Seed 2026 was used for the architecture, learning rate and epsilon decay comparisons. Shared reference runs appear in multiple comparisons. [Verified run inventory](runs.csv) · [Validation curve data](validation-curves.csv)

The 10×10 game uses 410 input features and 100 masked actions. Every shot earns −1. Checkpoint selection prioritizes completion rate, then minimizes mean shots.

## Architecture

**Hypothesis and method.** The 10×10 observation has more cells to represent than the 8×8 observation. Wider layers might help the network learn useful relationships among observed shots, at the cost of more computation per update. The width comparison used learning rate 0.00025, batch size 64 and 20,000 epsilon decay steps. Only the hidden-layer widths changed.

| Hidden layers | Learnable parameters | Best mean shots | Best checkpoint step | Final mean shots | Training time (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128/128 | 82,020 | 71.73 | 840,000 | **72.41** | 811.00 |
| **256/256** | 196,708 | **70.06** | 912,000 | 72.47 | 1,122.19 |
| 512/512 | 524,388 | 75.56 | 624,000 | 82.24 | 1,772.12 |

**Decision.** At its best checkpoint, 256/256 used 1.67 fewer shots than 128/128 and took 38% longer to train. Their final means were within 0.06 shots. The 512/512 run had the highest cost and highest shot count by both validation measures. We carried 256/256 into learning rate tuning because checkpoint selection was the objective. A single training seed cannot establish whether the ordering would hold across seeds, or whether width caused the later fluctuations.

## Learning rate

**Hypothesis and method.** Learning rate controls the size of the optimizer updates. A smaller rate might make Q estimates less sensitive to individual updates over this long budget. We fixed width at 256/256, batch size at 64 and epsilon decay at 20,000 steps. The 0.00025 architecture run served as the middle reference.

| Learning rate | Best mean shots | Best checkpoint step | Final mean shots | Training time (s) |
| ---: | ---: | ---: | ---: | ---: |
| 0.0005 | 84.97 | 264,000 | 93.66 | 1,180.10 |
| 0.00025 | 70.06 | 912,000 | 72.47 | 1,122.19 |
| **0.0001** | **67.64** | 888,000 | **69.54** | 1,032.71 |

**Decision.** Learning rate 0.0001 improved the best and final means by 2.42 and 2.93 shots relative to 0.00025. The marked increase in shots later in the 0.0005 run made its early checkpoint a poor description of the end-of-training policy. These outcomes support 0.0001 for subsequent experiments. The study compares observed policies under these settings and leaves the numerical cause of their differences open.

## Epsilon decay

**Hypothesis and method.** A longer decay maintains random legal exploration for more steps, which might make replay more diverse early in training. It also leaves fewer steps at epsilon 0.05 within the same budget. We compared 20,000 and 80,000 decay steps with learning rate 0.0001, width 256/256, batch 64 and training seed 2026. Epsilon declined from 1.0 to 0.05 after the same 512-step warm-up.

| Decay steps | Best mean shots | Best checkpoint step | Final mean shots | Training time (s) |
| ---: | ---: | ---: | ---: | ---: |
| 20,000 | 67.64 | 888,000 | 69.54 | 1,032.71 |
| **80,000** | **65.63** | 960,000 | **65.63** | 1,001.59 |

**Decision.** On seed 2026, the longer schedule improved the best score by 2.01 shots and the final score by 3.91 shots. We picked 80,000 for the multi-seed runs. The 20,000-step schedule was measured on seed 2026 only. The later 2027 and 2028 runs measure variability of the selected setting. A comparison of schedules across seeds would require paired runs of both schedules.

![Validation curves for architecture, learning rate, and epsilon decay](tuning-validation.png)

## Final configuration and seed sensitivity

| Setting | Selected value |
| --- | --- |
| Network | 410 → 256 → 256 → 100 |
| Learning rate / batch size | 0.0001 / 64 |
| Replay capacity / warm-up | 20,000 / 512 environment steps |
| Training frequency / target sync | Every 4 environment steps / every 500 optimizer updates |
| Gamma / epsilon | 1.0 / 1.0 → 0.05 over 80,000 environment steps after warm-up |
| Budget / device | 960,000 environment steps / CPU, 4 PyTorch threads |

| Seed | Best mean shots | Best step | Final mean shots | Completed episodes | Training (s) | Validation (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2026 | 65.63 | 960,000 | **65.63** | 12,739 | 1,001.59 | 36.43 |
| **2027** | **65.30** | 696,000 | 65.73 | 12,768 | 1,016.84 | 36.49 |
| 2028 | 72.08 | 912,000 | 72.19 | 12,269 | 1,042.94 | 37.55 |
| Mean ± sample SD | **67.67 ± 3.82** | | **67.85 ± 3.76** | | | |

Seed 2028's best checkpoint used **6.78 more shots** than seed 2027's on the same 100 boards. That spread is larger than the 2.01-shot gain observed when changing epsilon decay on seed 2026. All three seeds still completed every validation board at their selected checkpoints and at the budget endpoint. Changing the seed changes model initialization, the training board sequence, exploration and replay sampling. These runs do not isolate which source explains the spread. Three training seeds provide a descriptive sample of variability for one configuration.

Training plots aggregate completed episodes in 12,000-step bins by episode end step. Plotted loss is the mean of logged episode means, and epsilon is shown at each bin's end. Reward is the negative shot count. Validation plots retain the original evaluation times. Dots in the zoom panel mark the selected checkpoint per seed. [Training curve data](training-curves.csv)

![Training shot count, reward, loss, and epsilon across three seeds](multi-seed-training.png)

![Full validation curves with the selected checkpoints marked in the zoom panel](multi-seed-validation.png)

## Checkpoints and evaluation scope

Each released model is a 790,229-byte copy of its original best checkpoint, verified by SHA-256. All three loaded on CPU, produced a finite 1×100 Q vector, and completed a separate inference smoke game through the classic agent adapter in 63, 49 and 80 unique legal shots for seeds 2026, 2027 and 2028. Replaying the fixed validation manifest reproduced the original shot counts and termination flags for every board for each model. [Model manifest, hashes, and verification results](../../../models/masked_dqn/10x10/manifest.json)

The same validation boards guided tuning and checkpoint selection. Picking the lowest score among 40 validation points can favor a local minimum on that manifest, so the end-of-budget results are also reported. These scores describe validation, and held-out evaluation is reserved for Phase 11. The separate one-board inference smoke check verifies compatibility and legal play.
