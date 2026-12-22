# vm-00300 · Can the learner set its own unfamiliarity threshold?

**Complete · 2026-12-22.** Source `exp/vm-00300` · [Plan](../tasks/00315-envelope.md) · [Calibration](../dev/envelope_threshold.py) · [Fresh inputs](../dev/envelope_inputs.py) · [Assignment](../dev/envelope_run.py) · [Checks](../dev/envelope_check.py) · [Makefile](Makefile)

**The largest error in the last 96k training ticks proved too small for a shorter prediction check.** It marked 174 of 480 familiar A episodes as unfamiliar on a fresh stream. The training maximum and the 99.9th percentile both failed every schedule. The previously selected 0.125 threshold combined with visual keys gave perfect assignments on all six new orders.

[Watch the allocation](/home/user/data/research/visual-motor-agent/exp_00300/videos/route.mp4) · [Full results](/home/user/data/research/visual-motor-agent/exp_00300/summary.json) · [Thresholds and source hashes](/home/user/data/research/visual-motor-agent/exp_00300/bounds.json)

![Thresholds against fresh errors, starting phases and assignment results](images/accuracy.png)

## One training statistic

Before generating the new cases, take the 90,048 errors incurred during the last 192 episodes before the vm-00241 checkpoint at 960k. For each update use the sum of latent and pixel mean squared errors before the parameters changed. The archive contains a longer life. Only indices 810,432 through 900,479 supply the statistic.

Maximum was 0.0341093. A running maximum needs one scalar after the start of that period. Quantile was 0.0278802, the 89,958th smallest sum. The exact calculation used all 90,048 scalar sums (360,192 bytes at 32 bits each), in addition to the original two-component archive. Absolute kept the development threshold of 0.125 from [vm-00299](../00299-familiarity/README.md). This last value came from the open errors and stayed fixed before the new data.

For each episode, use the first 16 of 24 visible images to predict the last eight. Mark it unfamiliar if the error exceeds the threshold. Give occupied slots with a matching majority priority, then choose by visual similarity and the previous writer preference. The read choice uses the same mark on each independent 24-frame open history. No weights change in this test. The original training forecasts used **24** input frames, eight more than this check.

## Results

The original two phases each permute the same first three blocks six ways before returning to D. The new sample keeps the lengths and uses different board orbits, passive Discs seed 315 and random offsets from zero through six. All six fresh orders share those observations. There are 1,632 episodes in each order.

| Threshold | Correct, original start | Correct, old random starts | Correct, fresh starts | Worst fresh streak | Passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Maximum | 1,632 | 1,300–1,440 | 1,157–1,458 | 250 | 0/18 |
| Quantile | 1,154–1,630 | 1,151–1,157 | 1,155–1,368 | 411 | 0/18 |
| Absolute | 1,632 | 1,632 | 1,632 | 0 | 18/18 |

A pass requires at least 99% correct writer assignments, no streak above two mistakes and at least 95% correct open identification separately for each world. To advance also require at most two mistakes per fresh order. Neither training statistic produced a perfect fresh order. Absolute passed every condition, including all final open choices. Its new assignments offer evidence on fresh inputs, while the original open tests remain part of its calibration history.

**Perfect training assignments can hide a read error.** At the original start Maximum assigned every episode correctly. It identified only 560 of 896 open A histories because 336 got the unfamiliar mark. On the fresh stream both training statistics correctly flagged all 672 D histories and marked none of the 480 Discs histories unfamiliar. They also flagged 174 and 264 A histories respectively. With Maximum, the fresh A-first order followed by D and motion had used all three slots by the ninth A episode. A eventually split 66, 306 and 108 across those slots. Across orders, all fresh assignment errors affected A, ranging from 174 to 475 for Maximum and 264 to 477 for Quantile. D and Discs had none.

| Extra frames before the sample | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh A episodes | 86 | 61 | 64 | 64 | 69 | 76 | 60 |
| Maximum flags unfamiliar | 0 | 0 | 64 | 58 | 0 | 29 | 23 |

This timing dependence makes the mismatch in history length worth isolating. It does not establish a unique cause. The recorded losses also come from the changing model during training, while the probe uses the final checkpoint.

## Verification

The verifier checked the vm-00241 training prefix, the two derived statistics, exact agreement with the earlier Absolute assignments, and the new board orbits, motion, offsets, key values, forecast errors and route scores. All 45 tests passed. The closed exam stayed sealed. The new motion recording comes from one seed and each block order reuses the same keys.

Run on CPU with the vm-00222, vm-00241, vm-00290 and vm-00299 archives.

```sh
export OUT="$(mktemp -d)"
make test run
```

An independent run from a clean source tree reproduced every result file, chart and video byte for byte. The plan, Makefile and complete development tree matched the subsequent export of `exp/vm-00300`. That export passed 45 tests and reproduced the media again.

## Next

Decide who learns only once the first full 32-frame window has arrived. Compare 16 and 24 observations on the **same** eight targets. A future forecast must still be selected using only the frames available when it was made.
