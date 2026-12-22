# vm-00310 · Add D on an uninterrupted stream

**Complete · 2026-12-22.** Source `exp/vm-00310` · [Plan](../tasks/00325-ongoing.md) · [Learning](../dev/ongoing_train.py) · [Readout](../dev/ongoing_eval.py) · [Audit](../dev/ongoing_check.py) · [Makefile](Makefile)

**None of the three writers passed the primary test.** The two that assigned examples most accurately retained A and motion, but D plateaued around 78%, short of 80%. Immediate admission did learn D. Its visual lookup failed to retrieve motion even though that skill was present. Reading by prediction error instead passed all three late checks for that control.

[Watch the writers and their open predictions](/home/user/data/research/visual-motor-agent/exp_00310/videos/forecast.mp4) · [All results](/home/user/data/research/visual-motor-agent/exp_00310/summary.json)

![Writer activity and the difference between visual lookup and prediction error](images/accuracy.png)

## One observation stream and one working Transformer

We used the A-first sequence from [vm-00309](../00309-entry/README.md). A shifts a board of letters, D substitutes letters, and Discs shows moving targets. Across 48,000 ticks the rules changed both slowly and rapidly. No boundary or world was announced after the start.

All slots began from vm-00241 at 960k. It knew A and Discs. A single Transformer shared 2,683,392 weights. Each slot held 15,808 private values, two optimizer moments per value and a clock. Vision was frozen. AdamW used 0.00030. There was one update on the latest complete example at every tick from 38 through 48,000. The slots received 47,963 updates in total with no replay.

The active writer was selected from the 24 input frames and the original predictor's error on the eight subsequently observed targets. This frozen probe and visual router made the exact decisions audited in vm-00309. They had no access to later frames or training outcomes. A newly requested slot could be treated in three ways.

- **One** started writing and recording the visual center immediately.
- **Wait24** continued writing to an existing slot until 24 consecutive requests for the spare.
- **Provisional** wrote to the spare immediately but waited for 32 consecutive requests before recording its visual center. It never undid an update. Its two runs of 31 temporary assignments affected the predictor while leaving the routing sums untouched.

| Writer | Updates to slots 1 / 2 / 3 | Of these, crossing a change |
| --- | ---: | ---: |
| One | 27,204 / 20,218 / 541 | 2,097 / 2,639 / 534 |
| Wait24 | 19,599 / 20,736 / 7,628 | 1,985 / 3,150 / 135 |
| Provisional | 19,562 / 20,750 / 7,651 | 1,952 / 3,164 / 154 |

## Open scores

For each independent history the primary readout selected one forecast by the nearest committed visual center after 24 visible frames. It did not use observed targets from the future of that history. Joint is the fraction of 13,349 conflicting letter positions where both rules are correct at +7. D uses all 14,336 letters. Food counts 2,048 targets within two pixels at +8. Each cell gives **joint / D / food** percentages.

| Tick | One | Wait24 | Provisional |
| ---: | ---: | ---: | ---: |
| 0 | 0.20 / 6.80 / 55.91 | 0.20 / 6.80 / 55.91 | 0.20 / 6.80 / 55.91 |
| 500 | 0.15 / 6.76 / 53.81 | 0.15 / 6.76 / 53.81 | 0.15 / 6.76 / 53.81 |
| 3,000 | 17.43 / 20.66 / 55.86 | 12.89 / 14.33 / 56.25 | 18.71 / 20.66 / 56.49 |
| 6,000 | 53.37 / 59.31 / 56.69 | 33.58 / 35.15 / 57.28 | 34.50 / 36.15 / 57.23 |
| 12,000 | 63.83 / 70.27 / 38.92 | 58.79 / 61.58 / 58.45 | 61.23 / 64.14 / 58.50 |
| 24,000 | 76.31 / 83.06 / 13.96 | 75.30 / 77.79 / 60.35 | 75.63 / 78.00 / 60.50 |
| 36,000 | 78.66 / 85.50 / 17.58 | 75.08 / 77.05 / 56.25 | 76.05 / 78.01 / 56.01 |
| 48,000 | 77.14 / 84.15 / 16.70 | 75.85 / 77.43 / 58.54 | 76.16 / 77.69 / 58.50 |

No reading in any arm met 60% joint, 80% D and 45% food simultaneously. A fell from 88.09% to lows of 81.02%, 85.59% and 85.74% at 3k respectively. Final A was 83.87%, 87.80% and 87.81%. Food never fell below 53.81% for the two delayed methods. Final poison was 20.80%, 64.65% and 64.45%.

## Two failure modes

**One retained motion in slot 1, alongside A.** Of 7,504 pure motion examples, 7,497 went to slot 1. The visual lookup nevertheless sent 963 of 1,024 open motion histories to slot 3 at 24k. Choosing the predictor with the smallest error on observations 17–24 given 1–16 sent all 1,024 to slot 1 at every late reading. This alternative costs three extra suffix predictions per history.

| One using suffix error | Joint | D | Food |
| ---: | ---: | ---: | ---: |
| 24k | 79.75 | 83.06 | 59.13 |
| 36k | 82.61 | 85.50 | 55.66 |
| 48k | 78.96 | 84.15 | 58.11 |

**Changing the reader did not rescue the delayed writers.** All their open D histories selected slot 2 at 24k, 36k and 48k by either method. At 48k the other two slots each scored below 7% D. Provisional made only seven assignment mistakes on 42,693 pure examples, all motion examples sent to D. Its slot 2 also received 3,164 examples crossing boundaries. Those are a plausible source of interference. The table cannot tell us the cost of those updates.

## Checks and limits

The verifier checks the original movie, keys and assignments, all clocks, idle slots, common prefixes and starting state. It independently replays the first 963 updates through tick 1,000 and recounts every open score. All 84 tests passed. In the test files Key is the visual readout and Auto the suffix alternative. In the summary those are auto and suffix. The closed exam stayed sealed.

The suffix result is a diagnostic on one known sequence with a higher readout cost. The other starting points were tested only for routing in vm-00309. The original frozen predictor and the calibrated error threshold still supply the familiarity signal.

Use the project CPU and CUDA environments with vm-00222, vm-00241, vm-00290, vm-00294 and vm-00309.

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

A clean export of `exp/vm-00310` matched the source manifest and passed 84 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Keep the provisional writer, centers and open lookup fixed. Compare skipping windows that cross changes with skipping the same number at random within each slot. This tests whether mixed examples limit acquisition of D.
