# vm-00366 · What survives a 96-tick visit?

**Complete · 2026-12-22.** Source `exp/vm-00366` · [Plan](../tasks/00381-firstfour.md) · [Routing and safety check](../dev/firstfour_route.py) · [Training](../dev/firstfour_train.py) · [Evaluation](../dev/firstfour_eval.py) · [Audit](../dev/firstfour_check.py) · [Video](../dev/firstfour_media.py) · [Makefile](Makefile)

**All five 96-tick visits to adjustable worlds left a lasting change. Average prediction accuracy was essentially unchanged.** Each adjustable specialist kept four updates, and all five saved vectors survived exactly until the next visit. Three scores improved slightly and two declined. The mean benefit was **−0.028 percentage points** against a target of +1. At 64 ticks neither policy saved any new work.

[Watch the five short visits and return forecasts (68 seconds)](/home/user/data/research/visual-motor-agent/exp_00366/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00366/summary.json)

![First confirmation, return scores and minimum accuracy across seven worlds](images/accuracy.png)

[Before-training checks](/home/user/data/research/visual-motor-agent/exp_00366/gate.json) · [Five return comparisons](/home/user/data/research/visual-motor-agent/exp_00366/short.json) · [All 84 visits](/home/user/data/research/visual-motor-agent/exp_00366/visits.json)

## How much time does a change need?

The model observes 24 frames, predicts eight, and can learn once the full window is available. The visual router waits for 32 consecutive selections before admitting a writer. In this recording the first correct update came 57–61 ticks into a visit. Both policies required another 32 uninterrupted updates after a block closed before making that block permanent.

| Policy | First block | First confirmation by update number | First confirmation by visit tick | Visits with new work saved by exit |
| --- | ---: | ---: | ---: | ---: |
| One, previous policy | 32 | 64 | 120–124 | 50 of 60 |
| First, new policy | 4 | 36 | 92–96 | 55 of 60 |

First closes blocks at updates 4, 36, 68 and so on. At update 36 it confirms only the first four. If the writer changes, the remaining provisional changes roll back. The same timing applies to the weights, optimizer state and routing key. The inherited G run finished on its original schedule. Both policies used one saved AdamW history and 573,696 persistent specialist bytes, with the same temporary copies.

We trained First from [vm-00363 Trade](../00363-seventh/README.md) on the exact 48,000 observations from [vm-00364 One](../00364-sevenback/README.md), using the verified original One results as the control. Seed 379 gave seven worlds 12 visits each, lasting 64 to 1,994 ticks. Vision, the shared Transformer and the reference stayed frozen. A and Discs shared the reference. D, E, F, G and Breakout each had 15,808 adjustable values. Training had no switch labels, replay or schedule input.

## What did four updates buy?

We compare each specialist's confirmed accuracy just before its 96-tick visit with its confirmed accuracy at its next entry, before it can train again. Live exit includes tentative updates. Saved exit includes only confirmed updates. Letters use overall accuracy on the seventh future frame across 14,336 cells. Paddle uses a two-pixel tolerance on 1,024 histories at the eighth frame. The change is in percentage points, calculated before rounding.

| Policy | World | Visit ticks | Saved at | Before | Live exit | Saved exit | Return | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First | E | 705–800 | 94 | 89.418 | 89.083 | 89.160 | 89.160 | -0.258 |
| First | G | 3,306–3,401 | 95 | 89.690 | 89.865 | 89.788 | 89.788 | +0.098 |
| First | F | 27,087–27,182 | 95 | 89.746 | 89.732 | 89.823 | 89.823 | +0.077 |
| First | D | 31,256–31,351 | 92 | 89.342 | 89.655 | 89.383 | 89.383 | +0.042 |
| First | Breakout | 41,240–41,335 | 94 | 81.836 | 81.445 | 81.738 | 81.738 | -0.098 |
| One | E | 705–800 | — | 89.418 | 89.083 | 89.418 | 89.418 | +0.000 |
| One | G | 3,306–3,401 | — | 89.690 | 89.865 | 89.690 | 89.690 | +0.000 |
| One | F | 27,087–27,182 | — | 89.767 | 89.746 | 89.767 | 89.767 | +0.000 |
| One | D | 31,256–31,351 | — | 89.321 | 89.648 | 89.321 | 89.321 | +0.000 |
| One | Breakout | 41,240–41,335 | — | 81.836 | 81.738 | 81.836 | 81.836 | +0.000 |

The timing test passed. Each of the five saved vectors changed in at least 15,796 coordinates and was then identical at next entry. One kept its original vectors throughout these visits. The accuracy test required a mean advantage of one point and at least three positive differences. First met only the second condition. The paddle loss amounted to one fewer correct prediction. G, F and D had net gains of 14, 11 and 6 correct letters respectively. E lost 37. The four letter rules alone averaged −0.010 points.

### Why we scored the returning specialist separately

The usual pair measure requires both answers on the same disputed cell. A different specialist can change while the first one is away. Here are the corresponding pair scores for First.

| Visit | Pair | Before | Saved exit | Next entry |
| --- | ---: | ---: | ---: | ---: |
| G | D+G | 87.98 | 88.02 | 88.02 |
| F | D+F | 86.16 | 86.12 | 86.12 |
| D | D+G | 87.91 | 87.91 | 87.57 |

D improved by 0.042 points individually. D+G fell by 0.335 points between D's saved exit and its return. D's saved weights did not change in that interval. G had another visit. Reading the pair alone would have made this look like forgetting by D.

## Safety and longer visits

Before training we recomputed routing from the frozen visual observations and errors, including feedback from updated keys. The router chose the same keys and writers on every tick as One. Of the 31,481 updates, 699 used windows spanning a switch. Every one rolled back. Neither incorrect writes nor mixed windows entered permanent weights or keys. The router refused 4,195 observations.

| Count over 48,000 ticks | One | First |
| --- | ---: | ---: |
| New updates confirmed | 28,640 | 28,860 |
| Per adjustable specialist | 5,728 | 5,772 |
| Discarded | 2,803 | 2,587 |
| Still provisional at the end | 38 | 34 |
| Starts without saved optimizer history | 54 | 55 |
| Saved histories evicted | 45 | 51 |
| Updates at quarter rate | 30,116 | 30,261 |

First kept every update that One kept and four more on each of the 55 visits lasting at least 96 ticks to an adjustable world. Twenty of those 220 extra updates came from the five target visits. No new work was confirmed after its source visit ended. Separately, 32 inherited G updates were confirmed at tick 7 and 25 discarded.

The rule for learning rates stayed the same, but an earlier confirmation can evict a saved optimizer history. D displaced F at tick 31,347 in visit 52. The F run that began during visit 53 started with fresh moments and used 0.000075 instead of 0.00030 for 145 updates. Of those, 136 occurred during visit 53 and nine crossed into visit 54 and rolled back. This was the only rate difference. Longer-run results include that effect and the shifted block boundaries.

Mean exit scores over all 12 visits per adjustable world follow. D and G use D+G, F uses D+F, E uses overall accuracy and Breakout uses paddle. No drop reached the three-point limit.

| Visit | One live | First live | One saved | First saved |
| --- | ---: | ---: | ---: | ---: |
| D | 87.77 | 87.84 | 87.70 | 87.78 |
| E | 89.05 | 89.06 | 89.01 | 89.01 |
| F | 86.07 | 86.07 | 86.11 | 86.08 |
| G | 87.96 | 87.95 | 87.67 | 87.74 |
| Breakout | 80.12 | 80.05 | 79.99 | 79.87 |

Both policies passed all nine thresholds at all 130 readings in both views. The table gives each measure's own minimum across 71 checks from tick 24,000 onward.

| Minimum % | Floor | One live | First live | One saved | First saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| A+D | 60 | 86.20 | 86.20 | 86.20 | 86.20 |
| D+F | 60 | 85.86 | 85.90 | 85.79 | 85.90 |
| D+G | 60 | 87.31 | 87.39 | 87.31 | 87.39 |
| F+G | 60 | 87.11 | 87.11 | 86.90 | 86.96 |
| D | 80 | 89.14 | 89.15 | 89.14 | 89.15 |
| E | 80 | 88.59 | 88.57 | 88.71 | 88.60 |
| G | 80 | 89.56 | 89.63 | 89.53 | 89.58 |
| Discs food | 45 | 55.91 | 55.91 | 55.91 | 55.91 |
| Breakout paddle | 70 | 76.66 | 76.66 | 77.25 | 77.05 |

Final live D+F+G was 86.94% for First and 87.03% for One. Discs poison stayed at 61.62%. Both finished with only two ball hits in 1,005 forecasts. Paddle accuracy says little about ball prediction.

## Evidence and limits

Each of five already familiar skills had a single 96-tick visit. The small average covers different tasks and is descriptive. It cannot establish the value of repeated short visits or generalization to a new rule. The closed exam stayed sealed.

All 201 tests passed. A clean rerun reproduced the routing, model files, forecasts and visit measurements byte for byte. The audit independently checked the key updates, clocks and all saved states, reconstructed all 4,911 optimizer updates through tick 6,000, decoded 188 forecast files, checked CPU samples and recomputed all 260 score rows.

From this directory with the project environments and archives vm-00222, vm-00241, vm-00290, vm-00300, vm-00351, vm-00363 and vm-00364, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

The route target rejects unsafe assignments before the train target runs. The check target separately reconstructs optimizer arithmetic. None of its verification steps train the saved model.

A clean export of `exp/vm-00366` matched the source manifest and passed 201 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Test repeated 96-tick visits while G is still learning. Start both policies from the same early vm-00363 Trade checkpoint, alternate G with other worlds, and compare confirmed D+G on each return. This gives the four-update blocks room to accumulate. Retain the original 32-update confirmation delay and stop for mixed permanent writes or a loss of familiar skills.
