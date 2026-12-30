# F362 · Separate projections improve word search, with a tradeoff

**Neither approach passed on both runs** · [Plan](../tasks/00350-subword-separate.md)
· [Setup](../tasks/00350-subword-separate.json) · [Training](../dev/subword_separate.py)
· [Heads](../dev/separate_heads.py) · [Criteria](../dev/separate_probe.py)
· [Tests](../dev/test_subword_separate.py) · [CPU audit](../dev/audit362.py)

Giving prediction its own projection kept direction accuracy around
88% and raised related-word matching by four to five points.
Preventing prediction gradients from changing the writer gave
the best word search but cost five to six points of direction accuracy.

## Same stored messages, three designs

Start from [F314 Eight](../00314-subword-dose/README.md). Learn
to copy 64-ID messages, group neighboring passages, and forecast
past and future neighbors with a slowly moving teacher. Use 8,192
updates of 32 passages for each fit. The first Split is the exact
[F354](../00354-subword-relative/README.md) fit, reused after replay.
The second training order changes the new layers' initial weights,
training text positions and random substitutions. Both begin with
the same pretrained copier.

* **Split** uses one projection for word search and for the inputs
  of the two forecast heads.
* **Private** starts with two identical copies of the projection.
  Each learns its own task. Both update the writer.
* **Isolated** has the same separate projection but prevents the
  forecasts from changing the writer. Search and reconstruction
  still update the writer. Shared clipping can affect step size.

## Two training orders

All cells below are percentages. The first two columns are eight-way
related-word searches from separate open panels. Direction chooses
the preceding and following pieces independently among the two real
neighbors. Joint assigns them together. Neighbor tests eight choices.
Exact requires every one of 64 fresh subwords.

| Run | Projection | F313 | F328 | Direction | Joint | Neighbor | Exact |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | Split | 15.89 | 19.01 | 86.93 | 92.14 | 63.03 | 91.31 |
| 1 | Private | 19.79 | 23.05 | 87.44 | 93.18 | 66.48 | 90.48 |
| 1 | Isolated | 22.40 | 25.39 | 82.07 | 87.24 | 60.72 | 92.33 |
| 2 | Split | 15.49 | 19.27 | 86.96 | 92.17 | 61.39 | 91.31 |
| 2 | Private | 20.44 | 23.83 | 88.00 | 92.84 | 67.62 | 89.79 |
| 2 | Isolated | 22.92 | 25.91 | 80.71 | 86.94 | 60.68 | 91.50 |

The primary Isolated comparison passed on the first run. In the
second, direction fell 6.25 points and joint assignment 5.23
below Split. The plan allowed a drop of five points in each.
Private passed the second run. It missed the first F313 floor of
20% by 0.21 points on run one. Keep the two misses separate.

| Run and method | F313 gain [95%] | F328 gain [95%] | Whole fresh [95%] |
|---|---:|---:|---:|
| 1 Split | — | — | 91.31 [90.09, 92.48] |
| 1 Private | 3.91 [.91, 6.90] | 4.04 [.26, 7.68] | 90.48 [89.16, 91.75] |
| 1 Isolated | 6.51 [2.73, 10.42] | 6.38 [2.60, 10.16] | 92.33 [91.16, 93.46] |
| 2 Split | — | — | 91.31 [90.04, 92.43] |
| 2 Private | 4.95 [1.17, 8.59] | 4.56 [.91, 7.94] | 89.79 [88.48, 91.06] |
| 2 Isolated | 7.42 [3.39, 11.33] | 6.64 [2.99, 10.29] | 91.50 [90.23, 92.72] |

Gains in points compare the matching Split by paired gallery
resampling. Whole-message intervals resample the 2,048 passages.
They measure evaluation uncertainty conditional on the trained
models. Fresh individual ID accuracy was 99.80–99.85%. On older
F314 Eight messages the six readers recovered 29.57–32.72% of IDs
and zero full records. Separating heads does not solve that drift.

## Reproduce

Use b009fbbe on the 3090 with fresh OUT and archived DATA.
Run `make test preflight`, check setup and admit, then
`make run verify`. The initial Split results reproduced exactly.
Setup checked matched inputs, losses, isolated gradients and EMA.
Model replay, the separate CPU checks on all six results, the
decision audit and both dev suites passed. See
`~/data/research/llm-fundamentals/exp_00362/001_separate/`.
