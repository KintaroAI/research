# vm-00314 · Which examples should a writer skip?

**Complete · 2026-12-22.** Source `exp/vm-00314` · [Plan](../tasks/00329-selective.md) · [Masks](../dev/selective_train.py) · [Optimizer loop](../dev/ongoing_train.py) · [Checks](../dev/selective_check.py) · [Makefile](Makefile)

**Skipping windows that crossed a change raised D accuracy at 48k from 77.69% to 89.22%.** Skipping the same number at random gave 75.05%. The change-aware policy required hidden boundaries. It demonstrates the benefit available from choosing when to train, with the same image histories, writer assignments and open lookup.

[Watch the update decisions and forecasts](/home/user/data/research/visual-motor-agent/exp_00314/videos/forecast.mp4) · [All scores and counts](/home/user/data/research/visual-motor-agent/exp_00314/summary.json)

![Matched update counts, D accuracy and joint accuracy](images/accuracy.png)

## One stream, three choices of when to update

We reused the uninterrupted A-first 48,000 ticks from [vm-00310](../00310-ongoing/README.md), including all its Provisional writer choices. A shifts a board of letters, D substitutes letters and Discs supplies motion. The starting vm-00241 Transformer at 960k already knew A and Discs. The same frozen vision, 15,808 private values per slot, inherited AdamW moments and clocks, and 0.00030 learning rate were used throughout. No replay.

**All** is the recorded Provisional control. From tick 38 it performed one neural update on the latest 24 inputs and eight observed targets. **Pure** skipped any update where the world or rule changed within those 32 frames. **Matched** dropped the same number of updates in each slot between each pair of checkpoints, including the extra optimizer check at 1k. It used seed 329 and future counts. All three continued to update routing statistics. A skipped update advanced neither private weights, moments nor clock.

| Run | Single-world updates by slot | Mixed updates by slot | Total updates |
| --- | ---: | ---: | ---: |
| All | 17,610 / 17,586 / 7,497 | 1,952 / 3,164 / 154 | 47,963 |
| Pure | 17,610 / 17,586 / 7,497 | 0 / 0 / 0 | 42,693 |
| Matched | 15,866 / 14,929 / 7,346 | 1,744 / 2,657 / 151 | 42,693 |

The two new runs made exactly 17,610, 17,586 and 7,497 updates to slots 1, 2 and 3 respectively. Pure kept all seven pure motion mistakes that sent a window to the D slot. Matched skipped 4,552 single-world and 718 mixed windows. Matched first skipped at tick 543, Pure at 555.

## Retention and acquisition

The independent open lookup picked a slot from the nearest committed visual center after 24 frames. Scores are percentages. Joint requires both rules right at +7 on 13,349 positions with conflicting answers. D uses all 14,336 letters. Food at +8 requires a hit within two pixels of the target for 2,048 targets in 1,024 forecasts.

| Tick | All joint | Pure joint | Matched joint | All D | Pure D | Matched D | Pure food |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.20 | 0.20 | 0.20 | 6.80 | 6.80 | 6.80 | 55.91 |
| 500 | 0.15 | 0.15 | 0.15 | 6.76 | 6.76 | 6.76 | 53.81 |
| 3,000 | 18.71 | 8.41 | 7.66 | 20.66 | 10.88 | 9.65 | 56.25 |
| 6,000 | 34.50 | 76.80 | 36.74 | 36.15 | 78.79 | 38.38 | 57.32 |
| 12,000 | 61.23 | 82.64 | 58.15 | 64.14 | 85.30 | 60.32 | 58.40 |
| 24,000 | 75.63 | 85.15 | 81.17 | 78.00 | 88.69 | 83.55 | 60.40 |
| 36,000 | 76.05 | 86.04 | 81.53 | 78.01 | 89.03 | 83.15 | 56.88 |
| 48,000 | 76.16 | 86.04 | 73.86 | 77.69 | 89.22 | 75.05 | 58.74 |

Pure passed the simultaneous floors of 60% joint, 80% D and 45% food from 12k. All failed at every reading. Matched passed only at 24k and 36k. D was below 80% in every failure. At 48k, Pure also had 87.83% A and 65.04% poison. Both new runs had 58.74% food there. Each slot's update count alone cannot explain the D difference.

Over the last three checks Pure averaged 88.98% D and 85.74% joint. Its D advantage was **11.08 points over All and 8.40 over Matched**, both above the two-point criterion. Joint gained 9.80 and 6.89 points respectively. Under every policy the visual reader, the alternative based on prediction error and the forced D slot agreed on D at each late check.

## Almost all remaining errors came at the first visible frame

An additional count on Pure at 48k found 534 of 2,048 letters correct when the latest board had just appeared, or 26.07%. The next six starting ages together gave 12,256 of 12,288, or 99.74%. The first age accounted for 1,514 of 1,546 misses. This helps explain why the selected example in the video can look poor despite a high average. It is a descriptive breakdown on the same open set.

## Checks and limits

The checker reconstructed both masks, verified starting and untouched state, the common prefix, every clock and the negative loss markers for skipped updates. It independently replayed through tick 1,000 and recounted all scores. The 97 tests passed. The closed exam stayed sealed. The outcomes are one comparison on a known recording. Pure needs hidden changes and Matched knows future quotas. Neither is available to an ordinary online learner.

Use the project environments and vm-00222, vm-00241, vm-00290, vm-00294, vm-00309 and vm-00310 archives.

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

To reproduce the age breakdown on the saved forecasts from this directory, use the project's CPU Python with the same OUT.

```sh
PYTHONPATH=../dev ../dev/venv/bin/python - <<'PY'
import os
from pathlib import Path
import numpy as np
import writer_check as w

folder = Path(os.environ["OUT"]) / "Pure"
with np.load(folder/"selection.npz") as routes, np.load(folder/"test_48000.npz") as forecasts:
    images = forecasts["D_pixels"][routes["D_route"][-1], np.arange(896)]
guess, _ = w.decode("D", images, {})
target = w.targets()["D"][0]
print((guess.reshape(target.shape) == target).reshape(7, -1).sum(axis=1))
PY
```

A clean export of `exp/vm-00314` matched the source manifest and passed 97 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Test whether the learner can suppress updates using only changes in its own writer choices. Keep measuring against a random drop schedule with the same update counts.
