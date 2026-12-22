# vm-00340 · A sixth world within the previous storage budget

**Complete · 2026-12-22.** Source `exp/vm-00340` · [Plan](../tasks/00355-repack.md) · [Router](../dev/repack_route.py) · [Training](../dev/repack_train.py) · [Evaluation](../dev/repack_eval.py) · [Checks](../dev/repack_check.py) · [Makefile](Makefile)

**The new specialist learned F while D kept its old answers.** At 6k, paired accuracy on the three changed successors reached 85.86%, up from 5.92% with refusal alone. It held at 85.42% after 48k. The trade was to give up the optimizer histories of two other specialists and leave their predictions available.

[Watch the D and F forecasts](/home/user/data/research/visual-motor-agent/exp_00340/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00340/summary.json)

![Separate D and F predictions, paired accuracy and storage](images/accuracy.png)

## What changed at tick 44

We used the F recording from [vm-00339](../00339-nearby/README.md) and the same [vm-00337 Cede](../00337-relative/README.md) starting state. The old reader still had to produce a prediction on every query. After 32 successive rejections on high-error windows, the idle writer recruited one more specialist. It chose the most similar high-error key, which belonged to D. It copied the committed D values, two AdamW moments and clock. The current signature alone seeded the new key. No world names, switch flags, old examples or synthetic rehearsal entered training.

All predictors still use a single shared Transformer with fixed matrices and frozen vision. Each private vector has 15,808 entries. The previous three vectors each had a pair of optimizer moments. We discarded both pairs for E and Breakout and kept their values and keys for prediction. D and F now have independent values, optimizers and writable keys. A and Discs still read the fixed reference.

## How much state?

| Persistent bytes | Before | After |
| --- | ---: | ---: |
| Private weights | 189696 | 252928 |
| AdamW moments | 379392 | 252928 |
| Key sums | 65536 | 81920 |
| Three arrays together | 634624 | 587776 |
| Including recorded metadata | 634740 | 587893 |

This budget covers those float32 arrays and the listed clocks, counts, resident indices and mapping. It excludes the common model, vision, working copy, pending snapshot, other execution state, temporary allocations during the change and saved research records. It does not measure peak GPU memory. The bank gained one predictor and one key, but lost the ability to update E and Breakout during this trial.

## What F learned

D and F disagree on exactly 3 of the 16 cells of every matched board. For 896 pairs of histories, the paired score requires both answers to be correct seven ticks ahead on the same conflicting cell. Committed scores use the retained weights without the current temporary updates. All entries are percentages.

| Ticks | F overall | D conflict | F conflict | Paired D+F | Committed D+F |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 7.48 | 86.35 | 6.36 | 5.99 | 5.99 |
| 500 | 87.17 | 86.35 | 81.88 | 80.84 | 80.77 |
| 3,000 | 88.74 | 86.35 | 88.76 | 85.57 | 85.64 |
| 6,000 | 89.60 | 86.35 | 89.55 | 85.86 | 85.83 |
| 12,000 | 89.09 | 86.35 | 88.43 | 85.68 | 85.64 |
| 24,000 | 89.51 | 86.35 | 88.17 | 85.45 | 85.42 |
| 28,000 | 89.52 | 86.35 | 88.73 | 85.42 | 85.42 |
| 32,000 | 89.31 | 86.35 | 89.88 | 85.42 | 85.42 |
| 36,000 | 89.17 | 86.35 | 87.39 | 85.38 | 85.38 |
| 40,000 | 89.03 | 86.35 | 87.65 | 85.42 | 85.42 |
| 44,000 | 89.61 | 86.35 | 87.80 | 85.42 | 85.42 |
| 48,000 | 89.21 | 86.35 | 87.17 | 85.42 | 85.38 |

Every reading from 500 onward sent all 896 D histories to D and all 896 F histories to the new vector. Of 47,969 F-only windows, 1,149 were refused and 46,820 contributed to the new key. The waiting period left 43,627 training steps. Of these, 39,968 were confirmed, 3,601 rolled back and 58 remained temporary. All 12 mixed updates during the initial transition rolled back. The transition confirmed 32 previously pending Breakout steps. No pure F update went to D. The same-world count includes changes between F boards, including 31 confirmed steps spanning a board change.

Both live and committed predictions passed every late floor. At 48k, paired A+D scored 86.19%, D 89.42%, E 89.29%, food 55.91%, poison 61.62% and the paddle 774 of 1,024 (75.59%). **The ball still scored zero of 1,005.** Keeping the paddle is only partial retention of Breakout.

## Checks and limits

The 6k screen passed and the 48k repeat reproduced its prefix. The independent verifier audited source data, decisions, usage, changes to stored state, training and prediction scores. All 347 tests passed. The closed exam stayed sealed. This is one uninterrupted acquisition after the first switch. It does not tell us whether repeated switches will work or which part of the copied state helped.

From this directory with the project environments and archives vm-00222, vm-00241, vm-00290, vm-00300, vm-00318, vm-00337 and vm-00339, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

Use END=6000 in a separate empty output directory for the screen. The default runs 48k.

A clean export of `exp/vm-00340` matched the source manifest and passed 347 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Let all four private predictors take turns using the two optimizer histories. Compare against keeping two predictors permanently parked on the same six-world return stream.
