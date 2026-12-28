# c/00058 · Do better votes help the cells choose practice?

**Complete · 2026-12-28** · Source `c/00058` (`eaadec26`) · [Plan](../tasks/00049-live-practice.md) · [Training](../dev/live_practice.py) · [Scoring](../dev/live_score.py) · [Reproduce](Makefile)

**Correcting the votes that select practice hurt early prediction
on both fresh seeds.** Periodic again beat Random on correct pairs
at 64 steps. At 4,096 Random had the most correct pairs and the
lowest Brier under both readouts, on both seeds.

[Compare any checkpoint](/home/user/data/research/column/exp_00058/001_live/comparison.html) · [Scores and counts](/home/user/data/research/column/exp_00058/001_live/summary.json) · [Training records](/home/user/data/research/column/exp_00058/001_live/)

## Separate the choice of examples from how cells vote

[C57](../00057-practice-frequency/README.md) corrected how much
influence more common labels have at a prototype. On the two
original seeds this lowered joint Brier in all eight frozen tests.
Only Shared also maintained or improved the number of correct
pairs on both seeds. We tested the correction inside Shared on
fresh seeds 44 and 45. Both the noisy patterns and the eight
cells’ initial weights change with the seed.

Use [C54](../00054-cell-curiosity/README.md)'s local update and
two groups of four cells. Each step offers eight new scenes with
four equally likely patterns per field. Each group sees its own
field. For each candidate sum the variance of four cells’ forecasts
over the four labels. Shared picks the scene with the highest mean
disagreement across the two groups. Ties go to the first scene.

- **Corrected** uses the same criterion after dividing each
  prototype's observed label counts by one plus the cell's prior
  exposure to that label, preserving total evidence and restoring
  the original unit priors. Only earlier answers enter the scores.
- **Periodic** uses Shared three times then chooses the first
  scene of a fresh batch. **Random** takes the first scene every time.

Each run evaluates both scores on all 32,768 candidates. Only
the assigned policy chooses the 4,096 scenes. Each chosen scene
gives each group one local answer, for 8,192 answers and 32,768
cell updates per run. No replay. Each policy faces identical
inputs within seed. We apply both readouts to each fixed snapshot
on the same 4,096 held-out scenes generated after the training
stream. Joint Brier scores all 16 probabilities, lower is better.
Correct requires both top choices. The viewer also shows each
pattern's practice and errors plus losses and gains from the
preceding checkpoint at 0, 16, 64, 256, 1,024 and 4,096.

## The first 64 choices

Brier with correct pairs in parentheses. The last columns give
the least practice per field and the accuracy of the weakest of
the eight local patterns under each readout.

| Seed | Selection | Original | Adjusted | Min left / right | Worst original / adjusted |
|---|---|---|---|---|---|
| 44 | Random | 0.46277 (2958) | 0.45850 (3060) | 12 / 11 | 3.31% / 0.81% |
| 44 | Shared | 0.53804 (3146) | 0.53965 (3103) | 12 / 12 | 10.91% / 3.03% |
| 44 | Corrected | 0.57143 (2614) | 0.56955 (3027) | 5 / 13 | 12.12% / 12.12% |
| 44 | Periodic | 0.50289 (3453) | 0.49330 (3460) | 11 / 14 | 55.96% / 55.76% |
| 45 | Random | 0.40872 (3889) | 0.40466 (3894) | 12 / 12 | 91.75% / 92.04% |
| 45 | Shared | 0.49549 (3846) | 0.48341 (3854) | 12 / 9 | 81.90% / 82.97% |
| 45 | Corrected | 0.53992 (3121) | 0.52614 (3638) | 11 / 9 | 20.35% / 58.22% |
| 45 | Periodic | 0.46342 (3993) | 0.44792 (4002) | 11 / 6 | 94.41% / 95.40% |

Corrected changed 38 and 41 choices from Shared. With the same
adjusted readout it cost 76 and 216 correct pairs. Brier rose
on both seeds, meeting the rule for harm against both Shared
and Random. Within the original Shared states the C57 readout
gain also failed to repeat on seed 44.

**The early accuracy benefit of Periodic repeated.** Under original
votes it gained 495 and 104 correct pairs over Random here. It
gained 51 and 40 on [C55](../00055-random-exploration/README.md)'s
seeds 42 and 43. All four comparisons favored Random on Brier.

## After 4,096 choices

| Seed | Selection | Original | Adjusted | Min left / right | Worst original / adjusted |
|---|---|---|---|---|---|
| 44 | Random | 0.11448 (3853) | 0.11420 (3853) | 1008 / 998 | 87.75% / 87.75% |
| 44 | Shared | 0.25610 (3777) | 0.27334 (3725) | 373 / 598 | 85.45% / 79.74% |
| 44 | Corrected | 0.23123 (3503) | 0.26656 (3811) | 437 / 174 | 46.46% / 85.73% |
| 44 | Periodic | 0.20738 (3823) | 0.21894 (3832) | 576 / 496 | 84.62% / 86.83% |
| 45 | Random | 0.02147 (4050) | 0.02149 (4050) | 954 / 993 | 98.04% / 98.04% |
| 45 | Shared | 0.20551 (4017) | 0.21518 (4028) | 102 / 551 | 94.71% / 95.78% |
| 45 | Corrected | 0.18969 (3621) | 0.20166 (3978) | 72 / 766 | 55.88% / 93.05% |
| 45 | Periodic | 0.11107 (4006) | 0.11442 (3980) | 330 / 822 | 92.95% / 90.41% |

Corrected changed 3,033 and 2,994 choices from Shared. With
adjusted votes, Brier improved against Shared on both seeds but
the net changes in correct pairs were +86 and −50. This is
inconclusive. It still lost on Brier to Random on both seeds.

Changing just the readout of Corrected at 4,096 gained 308 and
357 correct pairs. Its Brier got worse on both. A readout can
change the most likely class while making the full forecast worse.

## Decision

Keep Random as the long-run reference. On these stationary
streams the cells benefit from different choices at different
times. The comparison gives no evidence yet on task changes.
Two fresh seeds and four related policies give a limited test.

**Next proposal.** Try Periodic through 64 then Random on the same
streams. Check whether it keeps the early accuracy gain and
matches Random at 4,096. Put the same 48 guided choices at the
end as a timing control. Compare frozen predictions along the way
before drawing conclusions about retention.

## Reproduction

Use Python 3.12.3 and PyTorch 2.10.0 in the column environment.
Each of eight CPU workers uses one thread. From this directory
run `make test verify` against the archive or
`make run verify OUT=/tmp/c58-fresh` with a new path.
The closed exam stayed sealed.

- [14 tests](/home/user/data/research/column/exp_00058/test.log) include exact Shared updates versus C54 and votes versus C57. [Training](/home/user/data/research/column/exp_00058/train.log) and [scoring](/home/user/data/research/column/exp_00058/score.log) used local scratch before copying the verified results.
- The [independent implementation](../dev/verify_live_practice.py) [reconstructed](/home/user/data/research/column/exp_00058/verify.log) 32,768 choices, 65,536 labels, 262,144 updates, 48 snapshots and 96 tests. A [full repeat](/home/user/data/research/column/exp_00058/repeat.log) matched all files byte for byte.
- [Browser checks](/home/user/data/research/column/exp_00058/browser.log) compared the [offline viewer](../dev/live_page.py) with the results at four widths and every checkpoint.
