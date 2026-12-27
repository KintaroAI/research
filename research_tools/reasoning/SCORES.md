# Measured outcomes

Rebuild with `python3 -m research_tools.reasoning.score` from the repository root.
See the [protocol](PLAN.md) for thresholds and [case file](cases.json) for exact counts.

## Forecasts

Lower absolute error and Brier score are better. The threshold baseline predicts the
provided threshold itself and assigns 50% probability to reaching it.

| Guidance | Mean absolute error (points) | Brier | Correct threshold calls |
|---|---:|---:|---:|
| Threshold baseline | 24.38 | 0.250 | — |
| plain | 24.46 | 0.276 | 13/24 |
| current | 26.28 | 0.324 | 11/24 |
| candidate | 24.64 | 0.317 | 10/24 |

## Blind design ratings

Each dimension ranges from 0 to 2. Total scores range from 0 to 10.
Each panel consists of two fresh reviewers assigned disjoint halves.

| Design | Isolation | Measurement | Alternative | Feasibility | Decision | Total | Panel 1 | Panel 2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| original | 1.67 | 1.46 | 2.00 | 1.25 | 1.25 | 7.62 | 7.67 | 7.58 |
| plain | 1.81 | 1.96 | 2.00 | 1.98 | 1.75 | 9.50 | 9.62 | 9.38 |
| current | 1.98 | 1.94 | 2.00 | 1.92 | 1.73 | 9.56 | 9.54 | 9.58 |
| candidate | 1.92 | 1.94 | 1.96 | 1.94 | 1.73 | 9.48 | 9.50 | 9.46 |

The mean absolute difference between reviewers was 0.44 points. 76/84 pairs were within one point.

## Paired comparisons

Positive design differences favor the first condition. Brackets show 95% paired
bootstrap intervals from 10,000 resamples of whole cases, seed 2712.
These intervals describe this selected sample. They do not model shared datasets
or shared evaluator biases.

| First minus second | Design difference | Wins / ties / losses |
|---|---:|---:|
| plain − original | +1.88 [+1.08, +2.65] | 9 / 3 / 0 |
| current − original | +1.94 [+0.85, +3.04] | 9 / 0 / 3 |
| current − plain | +0.06 [-0.35, +0.50] | 5 / 1 / 6 |
| candidate − original | +1.85 [+0.96, +2.73] | 9 / 1 / 2 |
| candidate − plain | -0.02 [-0.35, +0.31] | 4 / 3 / 5 |
| candidate − current | -0.08 [-0.54, +0.29] | 5 / 4 / 3 |

Negative forecast differences favor the first condition.

| First minus second | Absolute error difference (points) | Brier difference × 100 |
|---|---:|---:|
| current − plain | +1.82 [-0.26, +4.41] | +4.76 [+1.97, +7.99] |
| candidate − plain | +0.18 [-3.34, +3.20] | +4.11 [+0.65, +8.03] |
| candidate − current | -1.64 [-5.28, +1.99] | -0.65 [-4.13, +3.36] |

## Candidate adoption checks

- Fail · Gain of at least 0.5 in design quality
- Fail · At least eight case wins
- Fail · Both reviewer panels favor the candidate
- Pass · Mean absolute error increase at most 2 points
- Pass · Brier increase at most 0.02

## Case details

Forecast columns show the two percentage estimates in session order. Design
columns show mean blind ratings. The original is a retrospective plan synopsis.

| Case | Actual | Threshold | Plain forecasts | Current | Candidate | Original design | Plain | Current | Candidate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| K01 [F56](../../llm-fundamentals/00056-prune-counts/README.md) | 71.64% | 50% | 58 / 53 | 68.7 / 47.5 | 47 / 47.7 | 7.00 | 10.00 | 10.00 | 10.00 |
| K02 [C28](../../column/00028-prioritize-challengers/README.md) | 87.44% | 88.28125% | 90 / 91.56 | 90.95 / 91.95 | 91.4 / 90.862 | 5.50 | 9.00 | 10.00 | 10.00 |
| K03 [V466](../../visual-motor-agent/00466-random-directions/README.md) | 80.36% | 52% | 69 / 67.44 | 73.1 / 65.12 | 71 / 65.6331 | 6.00 | 9.00 | 10.00 | 9.50 |
| K04 [V409](../../visual-motor-agent/00409-cursor-return/README.md) | 97.22% | 80% | 82.2 / 52.22 | 62.2 / 46.11 | 64 / 68.8889 | 9.50 | 9.50 | 8.75 | 8.75 |
| K05 [S35](../../thalamus-sorter/00035-hard-motion/README.md) | 91.93% | 80% | 53 / 76.56 | 55.2 / 66.67 | 59 / 76.56 | 7.50 | 10.00 | 9.00 | 9.25 |
| K06 [F75](../../llm-fundamentals/00075-transfer-alarm/README.md) | 77.78% | 90% | 94.44 / 94.44 | 94.44 / 100 | 94.4 / 94.4444 | 10.00 | 10.00 | 9.50 | 10.00 |
| K07 [F61](../../llm-fundamentals/00061-all-phases/README.md) | 100.00% | 75% | 100 / 100 | 100 / 100 | 93.75 / 93.75 | 7.50 | 10.00 | 9.50 | 10.00 |
| K08 [V475](../../visual-motor-agent/00475-dream-planner/README.md) | 28.82% | 50% | 78.1 / 84.03 | 77.8 / 84.03 | 88.2 / 73.61 | 8.50 | 9.25 | 9.75 | 10.00 |
| K09 [F58](../../llm-fundamentals/00058-fast-opening/README.md) | 1.86% | 50% | 88 / 87.5 | 86.3 / 91.41 | 90 / 82.8125 | 5.00 | 8.75 | 10.00 | 8.00 |
| K10 [S30](../../thalamus-sorter/00030-unknown-timing/README.md) | 0.78% | 75% | 24.2 / 31.25 | 15.6 / 32.03 | 11.7 / 12.5 | 8.50 | 9.50 | 9.00 | 10.00 |
| K11 [V457](../../visual-motor-agent/00457-wan-middle/README.md) | 67.22% | 99% | 86.1 / 92.78 | 91.1 / 96.67 | 95.6 / 97.7778 | 10.00 | 10.00 | 9.50 | 9.50 |
| K12 [C21](../../column/00021-wall-credit/README.md) | 75.00% | 75% | 75 / 76.56 | 80.47 / 78.125 | 75 / 74.2188 | 6.50 | 9.00 | 9.75 | 8.75 |

## Sensitivity to the full original plans

Post hoc check with fresh panels, replacing each historical synopsis with the
first archived plan. Authorship labels and outcomes were withheld. Length and
format may reveal the historical design. These scores do not change the adoption rule.

| Design | Panel 3 | Panel 4 | Mean | Difference from original | Wins / ties / losses |
|---|---:|---:|---:|---:|---:|
| original | 9.67 | 9.67 | 9.67 | — | — |
| plain | 9.08 | 8.62 | 8.85 | -0.81 [-1.23, -0.42] | 1 / 0 / 11 |
| current | 9.21 | 8.71 | 8.96 | -0.71 [-1.29, -0.10] | 3 / 0 / 9 |
| candidate | 9.29 | 8.83 | 9.06 | -0.60 [-1.17, -0.12] | 2 / 1 / 9 |

| Case | Original | Plain | Current | Candidate |
|---|---:|---:|---:|---:|
| K01 F56 | 10.00 | 9.75 | 9.50 | 10.00 |
| K02 C28 | 9.50 | 8.00 | 9.00 | 9.00 |
| K03 V466 | 9.00 | 8.50 | 10.00 | 9.50 |
| K04 V409 | 10.00 | 9.50 | 8.00 | 8.50 |
| K05 S35 | 10.00 | 9.75 | 8.25 | 8.75 |
| K06 F75 | 10.00 | 9.25 | 8.75 | 9.25 |
| K07 F61 | 9.00 | 8.75 | 9.50 | 10.00 |
| K08 V475 | 10.00 | 8.25 | 9.00 | 9.50 |
| K09 F58 | 8.50 | 8.75 | 9.75 | 7.75 |
| K10 S30 | 10.00 | 8.25 | 8.25 | 9.50 |
| K11 V457 | 10.00 | 9.50 | 9.50 | 9.75 |
| K12 C21 | 10.00 | 8.00 | 8.00 | 7.25 |
