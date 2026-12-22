# vm-00342 · Which part of a specialist makes the next one learn faster?

**Complete · 2026-12-22.** Source `exp/vm-00342` · [Plan](../tasks/00357-inherit.md) · [Routing](../dev/inherit_route.py) · [Initialization](../dev/inherit_train.py) · [Evaluation](../dev/inherit_eval.py) · [Audit](../dev/inherit_check.py) · [Makefile](Makefile)

**Both pieces helped early on.** At 250 ticks the new specialist reached 61.31% paired D+F with the parent weights and optimizer history. It reached 26.41% with just the weights, and 1.45% starting at the fixed reference. These are committed scores. By 6k all three exceeded 85%.

[Watch how the three initializations learned](/home/user/data/research/visual-motor-agent/exp_00342/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00342/summary.json)

![Acquisition speed on the three conflicting successors](images/accuracy.png)

## Comparison

We repeated the first 6k ticks of [vm-00340](../00340-repack/README.md) on the original arrival recording. At tick 44 the highest matching eligible key chose D as the parent. Each arm acquired its own private vector, using storage released by dropping the optimizer histories of the two other specialists.

- **Full** copied committed D values, both AdamW moments and the clock (911,264 steps).
- **Values** copied the same values and started with zero moments and step zero.
- **Base** copied the fixed vm-00241 reference values with zero moments and step zero. The reference had previous training on A and Discs.

The matrices and vision stayed frozen. All arms saw exactly the same observations and training slots. The new vector received only the current completed window as each update became due. Each arm kept its own optimizer after recruitment. No old examples entered training. All 896 F histories went to the new specialist from tick 44 at every reading. Forcing the new predictor for F gave the same scores. The differences on F therefore arise after routing. Six A queries also chose the new specialist at tick 44, so the new key could temporarily affect other skills.

## The trajectory

Paired D+F counts a cell only if both predictions are right where the two letter rules disagree. Each of 896 matched pairs contributes three such cells seven ticks ahead. At 44 the live reader includes one update, while the committed reader still sees the initialization. The first 60% readings were 250, 500 and 3,000 ticks respectively for both readers. Exact crossing times between checks are unknown.

| Tick | Full live | Values live | Base live | Full committed | Values committed | Base committed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 5.99 | 5.99 | 5.99 | 5.99 | 5.99 | 5.99 |
| 44 | 0.37 | 0.45 | 5.99 | 0.41 | 0.41 | 5.99 |
| 64 | 2.49 | 1.64 | 5.92 | 0.41 | 0.41 | 5.99 |
| 100 | 13.47 | 7.07 | 5.58 | 0.41 | 0.41 | 5.99 |
| 150 | 31.14 | 15.10 | 1.34 | 15.25 | 7.81 | 5.65 |
| 250 | 72.10 | 37.20 | 0.78 | 61.31 | 26.41 | 1.45 |
| 500 | 80.84 | 78.91 | 6.70 | 80.77 | 78.72 | 3.83 |
| 1,000 | 81.25 | 81.03 | 16.78 | 81.25 | 80.92 | 17.37 |
| 3,000 | 85.57 | 85.42 | 79.39 | 85.64 | 85.23 | 78.68 |
| 6,000 | 85.86 | 85.94 | 85.42 | 85.83 | 85.83 | 85.49 |

The two planned contrasts at 250 were **+34.90 points** for inheriting the optimizer state as a bundle and **+24.96 points** for inheriting D values with both optimizers fresh. Both clear the five-point threshold. By 500 the first contrast had fallen to 2.05 points.

At recruitment, the copied predictor already recognized 89.95% of the unchanged cells in F but got only 1.15% of the changed cells right. At 250 the corresponding committed scores were 88.62% and 61.53% with Full. A high overall score immediately after copying says little about what was learned.

| At 6k, live | F overall | Unchanged | Conflicting | D conflict | Paired D+F |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full | 89.60 | 89.61 | 89.55 | 86.35 | 85.86 |
| Values | 89.59 | 89.59 | 89.58 | 86.35 | 85.94 |
| Base | 86.55 | 86.49 | 86.83 | 86.35 | 85.42 |

At 6k all three kept paired A+D at 86.19%, D at 89.42%, E at 89.29%, food at 55.91% and poison at 61.62%. Paddle scored 774 of 1,024 and ball zero of 1,005. Both readers passed the prescribed end checks on all arms.

## Checks and limits

The Full control reproduced the original training trace and common checkpoints. The verifier traced the openings, the copied and reset state, routing, clocks and promotions, replayed all three arms through 1,000 ticks and checked forecasts and scores. All 362 tests passed. The closed exam stayed sealed. This comparison uses one closely related parent and child and one order of arrival. The optimizer effect combines clock, first moment and second moment. It cannot distinguish them.

From this directory with the project environments and archives vm-00222, vm-00241, vm-00290, vm-00300, vm-00318, vm-00337, vm-00339 and vm-00340, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

The fixed 6k recording prefix is identical for all three arms.

A clean export of `exp/vm-00342` matched the source manifest and passed 362 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Separate bias correction at a large step count from the learned first and second moments. Check whether a smaller update after losing optimizer history keeps the six-world paddle score stable.
