# vm-00292 · Does subtracting the stationary scene help?

**Complete · 2026-12-22.** Source `exp/vm-00292` · [Plan](../tasks/00307-centering.md) · [Representations](../dev/centering_model.py) · [Checks](../dev/centering_check.py) · [Makefile](Makefile)

**Both ways of removing stationary activity failed all twelve tests.** In the original order, each used the final spare slot on the second motion episode. Neither could reserve a separate slot for A. The original representation passed four conditions.

[Watch the assignments](/home/user/data/research/visual-motor-agent/exp_00292/videos/route.mp4) · [Chart](/home/user/data/research/visual-motor-agent/exp_00292/images/accuracy.png) · [Details](/home/user/data/research/visual-motor-agent/exp_00292/summary.json)

![Routing under three ways to remove baseline activity](images/accuracy.png)

## What changed

[vm-00290](../00290-spread/README.md) could often separate two rules on the same letters if D (substitution) arrived before A (spatial shift). In the reverse order, a slot containing only A often accepted D too. We asked whether removing the activity shared by all clips at each location would improve the distinction.

For each 24-frame history use the same six visual clips, 64 channels and 16 locations. Change only the baseline subtracted from each channel before summing products across adjacent clips at the same location.

- **Global** subtracts the channel average over all six clips and all locations.
- **Local** subtracts the average over the six clips at each location separately.
- **Delta** takes differences from the preceding clip, leaving five differences and four consecutive pairs.

Normalize the resulting channel matrix. Spread chooses the sum with the highest cosine similarity, or recruits an empty slot when similarity is below threshold. For a slot with fewer than eight examples the threshold is 0.50. Thereafter it is the norm of the sum divided by the number of examples, minus 0.20. Add the input to the chosen sum. No predictor weights change. The selector receives episode boundaries but no rule labels or visit boundaries.

## Incorrect assignments out of 1,632

We permuted the same first three blocks of A, D and Discs (M), then appended a second D block. Offset shifts the 24-frame slice forward zero to six frames in each episode. The scoring code finds the best single one-to-one assignment of slots to skills across the whole stream. The twelve conditions reuse the same episodes.

| First blocks | Global | Local | Delta | Global, offset | Local, offset | Delta, offset |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| D M A | 1 | 481 | 482 | 3 | 699 | 482 |
| D A M | 373 | 377 | 479 | 479 | 383 | 478 |
| M D A | 1 | 959 | 959 | 3 | 701 | 959 |
| M A D | 480 | 959 | 959 | 479 | 740 | 959 |
| A D M | 480 | 474 | 479 | 959 | 358 | 622 |
| A M D | 480 | 210 | 479 | 479 | 360 | 478 |

The target was 99% assignment accuracy, no more than two consecutive mistakes and at least 95% final classification accuracy on open histories for every skill. Even the best Local result missed 210 episodes. Neither alternative cleared the first requirement in any condition.

### What went wrong

In D M A at the original phase, all 192 opening D episodes went to slot one. Local sent the first motion episode to slot two and all 479 subsequent motion episodes to slot three. Delta split motion 2/478. Both sent every A episode to the original D slot.

In A D M at the original phase, Local used all three slots in just four A episodes. A ended up distributed 8/197/275 across the slots. The first D block split 0/190/2, then all 480 motion episodes went to slot three. Delta reserved only two slots for A, but D still shared the one that had received 479 of 480 A episodes.

**Keep the original representation for the next comparison.** The thresholds were chosen for Global. These results show that changing the baseline alone breaks recruitment with the existing thresholds. A different recruitment rule may still make useful choices from changing activity. No downstream retention follows from these assignment counts.

## Verification

All 18,240 keys were independently reconstructed from 6,080 histories. No zero-length key required fallback. Global matched the original Spread decisions and scores exactly. The audit verified all 58,752 assignments and 405,504 open choices, including visit ends. The closed exam stayed unopened.

From this directory use the project CPU environment with the vm-00222 vision, vm-00243 motion tape and vm-00290 reference.

```sh
export OUT="$(mktemp -d)"
make test run
```

A clean export of `exp/vm-00292` passed 56 tests. All result files, the chart and the video reproduced byte for byte.

## Next

Use the candidate predictor's own error as a second check on familiarity. An input can resemble a known situation yet make its established predictor much less accurate than usual.
