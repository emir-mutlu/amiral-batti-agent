# Held-out evaluation

Each agent played the same 1,000 uniform boards per size. The board namespace is `test` and the root seed is 14226. Lower mean shots are better. The main ranking uses released checkpoints. Oracle sees a ship after its first hit and appears separately. Both DQN agents used frozen weights and greedy masked inference. The hybrid model used its training CSP profile.

![Mean shots](means.png)

![Shot distribution](distribution.png)

Boxes show medians and quartiles with 1.5 IQR whiskers. Each panel separates the privileged reference.

## Game statistics

Sample SD uses n−1. P95 uses linear interpolation. Decision time is total selection time divided by total shots. Game seconds sum individual game durations across workers.

### 6x6 · Published agents

| Agent | Mean | Median | SD | Min | Max | P95 | Complete | ms/shot | Game s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Probabilistic | 17.95 | 18.0 | 3.71 | 7 | 26 | 24.00 | 100.0% | 19.3157 | 346.90 |
| DataGenetics | 18.07 | 18.0 | 3.67 | 9 | 26 | 24.00 | 100.0% | 0.2935 | 5.49 |
| Hybrid DQN | 20.11 | 20.0 | 4.04 | 8 | 31 | 27.00 | 100.0% | 21.2027 | 426.84 |
| Hunt-target plus | 20.29 | 21.0 | 3.80 | 8 | 29 | 26.00 | 100.0% | 0.0004 | 0.15 |
| Masked DQN | 20.39 | 20.0 | 4.43 | 9 | 35 | 28.00 | 100.0% | 0.1271 | 2.79 |
| Parity | 22.29 | 23.0 | 4.08 | 10 | 31 | 28.00 | 100.0% | 0.0004 | 0.15 |
| Hunt-target | 24.10 | 24.0 | 5.44 | 9 | 36 | 33.00 | 100.0% | 0.0004 | 0.16 |
| Random | 32.36 | 33.0 | 3.51 | 16 | 36 | 36.00 | 100.0% | 0.0004 | 0.20 |

### 6x6 · Separate references

| Agent | Mean | Median | SD | Min | Max | P95 | Complete | ms/shot | Game s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Oracle* | 16.46 | 16.0 | 4.09 | 7 | 26 | 23.00 | 100.0% | 14.1818 | 233.74 |

### 8x8 · Published agents

| Agent | Mean | Median | SD | Min | Max | P95 | Complete | ms/shot | Game s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DataGenetics | 29.61 | 29.0 | 6.27 | 14 | 46 | 41.00 | 100.0% | 0.5596 | 16.86 |
| Probabilistic | 29.70 | 29.0 | 6.09 | 15 | 47 | 41.00 | 100.0% | 39.5247 | 1174.21 |
| Hunt-target plus | 35.00 | 36.0 | 5.87 | 19 | 48 | 43.00 | 100.0% | 0.0003 | 0.22 |
| Hybrid DQN | 36.49 | 36.0 | 6.77 | 22 | 55 | 49.00 | 100.0% | 11.6541 | 425.97 |
| Masked DQN | 38.62 | 38.0 | 8.05 | 20 | 62 | 54.00 | 100.0% | 0.1244 | 5.11 |
| Parity | 39.27 | 40.0 | 6.22 | 13 | 55 | 48.00 | 100.0% | 0.0003 | 0.22 |
| Hunt-target | 42.53 | 42.0 | 8.35 | 21 | 64 | 57.00 | 100.0% | 0.0004 | 0.23 |
| Random | 59.98 | 61.0 | 4.19 | 40 | 64 | 64.00 | 100.0% | 0.0003 | 0.27 |

### 8x8 · Separate references

| Agent | Mean | Median | SD | Min | Max | P95 | Complete | ms/shot | Game s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Oracle* | 27.29 | 27.0 | 6.51 | 13 | 45 | 39.00 | 100.0% | 34.2051 | 933.95 |
| Normal 2026 | 38.38 | 38.0 | 7.93 | 17 | 60 | 52.00 | 100.0% | 0.1113 | 4.56 |

### 10x10 · Published agents

| Agent | Mean | Median | SD | Min | Max | P95 | Complete | ms/shot | Game s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Probabilistic | 44.35 | 44.0 | 9.04 | 21 | 69 | 61.00 | 100.0% | 26.4224 | 1172.45 |
| DataGenetics | 44.95 | 45.0 | 9.06 | 22 | 70 | 61.00 | 100.0% | 0.9855 | 44.73 |
| Hunt-target plus | 54.44 | 56.0 | 8.25 | 25 | 71 | 66.00 | 100.0% | 0.0003 | 0.31 |
| Hybrid DQN | 55.41 | 54.0 | 11.36 | 28 | 90 | 78.00 | 100.0% | 12.0665 | 669.58 |
| Parity | 61.26 | 62.0 | 8.47 | 27 | 79 | 73.00 | 100.0% | 0.0003 | 0.32 |
| Hunt-target | 66.66 | 66.0 | 12.95 | 30 | 100 | 89.00 | 100.0% | 0.0004 | 0.34 |
| Masked DQN | 67.43 | 67.0 | 10.62 | 41 | 98 | 85.00 | 100.0% | 0.1485 | 10.55 |
| Random | 95.21 | 97.0 | 4.92 | 56 | 100 | 100.00 | 100.0% | 0.0003 | 0.40 |

### 10x10 · Separate references

| Agent | Mean | Median | SD | Min | Max | P95 | Complete | ms/shot | Game s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Oracle* | 42.62 | 42.0 | 9.58 | 19 | 69 | 61.00 | 100.0% | 20.3379 | 867.28 |
| Normal 2026 | 64.71 | 63.0 | 10.81 | 38 | 100 | 85.00 | 100.0% | 0.1422 | 9.70 |

## Paired comparison

Savings are normal minus hybrid shots, divided by the normal mean for percentages. Positive values favor hybrid. The 6×6 normal checkpoint serves both comparisons.

| Size | Normal baseline | Mean saved | Improvement | Fewer / equal / more |
|---|---|---:|---:|---|
| 6x6 | published | +0.27 | +1.33% | 476 / 62 / 462 |
| 6x6 | matched_2026 | +0.27 | +1.33% | 476 / 62 / 462 |
| 8x8 | published | +2.13 | +5.51% | 552 / 40 / 408 |
| 8x8 | matched_2026 | +1.88 | +4.90% | 531 / 40 / 429 |
| 10x10 | published | +12.02 | +17.83% | 771 / 14 / 215 |
| 10x10 | matched_2026 | +9.30 | +14.37% | 729 / 23 / 248 |

## Scope and historical coverage

We retained every independent uniform draw, including repeated physical layouts. A distinct seed can reproduce a previous fleet. Counts below refer to draws matching reconstructed historical layouts. An unmatched draw can still have occurred in an unrecorded game.

Partial coverage. Only available local RL logs with identifiable seeds. Missing runs, unlogged games and historical generator changes cannot be ruled out.

Scanned 124 metric files. 0 paths had missing or unusable data. Recorded training roots were [2026, 2027, 2028] and validation roots were [9126]. See protocol.json for coverage details.

- 6x6 had 430 training matches, 3 validation matches and 7 repeated draws within the evaluation. Distinct logged seeds checked were 31904 training and 100 validation.
- 8x8 had 0 training matches, 0 validation matches and 0 repeated draws within the evaluation. Distinct logged seeds checked were 71664 training and 100 validation.
- 10x10 had 0 training matches, 0 validation matches and 0 repeated draws within the evaluation. Distinct logged seeds checked were 40349 training and 100 validation.

Only one hybrid training seed (2026) is available. A matched seed still permits different initial weights and training trajectories. The comparisons cannot isolate a causal CSP effect. Model choices were fixed before scoring. No tuning uses these results.

Preparation took 8.85 s. The evaluation invocation took 809.53 s with 8 worker(s) and 1 Torch thread(s) per worker. It reused 0 previously completed boards. Parallel decision timings include contention.

[Per-game data](games.csv) · [Summary](summary.csv) · [All paired differences](paired_games.csv) · [Pair statistics](paired_summary.csv) · [Protocol](protocol.json) · [Verification](verification.json)

## Runtime

| Board | Wall seconds |
|---|---:|
| 6x6 | 130.74 |
| 8x8 | 324.67 |
| 10x10 | 351.95 |

Preparation and evaluation together took 818.37 seconds.
