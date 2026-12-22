# vm-00291 · One mistake during 1,632 episodes

**Complete · 2026-12-22.** Source `exp/vm-00291` · [Plan](../tasks/00306-writers.md) · [Writer](../dev/writer_train.py) · [Evaluation](../dev/writer_eval.py) · [Checks](../dev/writer_check.py) · [Makefile](Makefile)

**Sending one episode of A to the D predictor dropped its D accuracy from 89.02% to 27.71%.** It stayed there for the remaining 226,000 ticks of A. A small preference for the previous writer changed exactly one decision in the whole run. That preserved D at 89.02% throughout A. One episode back on D restored D to 88.62%, so a final score alone would have missed the failure.

[Watch the disputed episode and the forecasts](/home/user/data/research/visual-motor-agent/exp_00291/videos/forecast.mp4) · [All 43 readings per arm](/home/user/data/research/visual-motor-agent/exp_00291/summary.json)

![Writer assignments and prediction accuracy through the four visits](images/accuracy.png)

## Which predictor learns?

We trained three copies of [vm-00241](../00241-discs/README.md) at 960k with their own optimizer states and common frozen vm-00222 vision. One seed, 96k ticks of D, 240k Discs, 240k A and 240k D, on an RTX 3090. Each 500-tick episode gave 469 updates to one predictor. There was no replay. The router knew the 500-tick boundaries. It received no world identity or change signal.

[Spread](../00290-spread/README.md) builds a key from correlations between successive encoded clips in the first 24 images. It can open a spare for a poor match and otherwise picks the closest occupied slot by cosine. Guard keeps the previous writer if an occupied challenger wins by at most 0.05. It never blocks opening a spare. This threshold was chosen after seeing a 0.0017 advantage for D on the 28th A episode. This is a controlled intervention on a known error.

Both arms read using the same independent lookup for each open 24-frame history. There is no preference for the previous slot at test time. The selected slot forecasts eight frames. We scored joint as the fraction of 13,349 conflicting letter positions correct for **both** rules at +7. Each rule has 14,336 positions. Discs scores use 2,048 targets each for food and poison within two pixels at +8.

## Damage and recovery

D below is the score of the first predictor even when forced. Both arms selected it on all 896 open D histories at each row. Food was the same across arms.

| Tick | Event | Spread joint | Guard joint | Spread D | Guard D | Food |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 24,000 | First deadline | 86.40 | 86.40 | 88.32 | 88.32 | 55.91 |
| 96,000 | End D | 86.51 | 86.51 | 89.02 | 89.02 | 55.91 |
| 336,000 | End Discs | 86.51 | 86.51 | 89.02 | 89.02 | 59.23 |
| 336,500 | First A | 61.32 | 61.32 | 89.02 | 89.02 | 59.23 |
| 349,500 | Before A episode 28 | 85.76 | 85.76 | 89.02 | 89.02 | 59.23 |
| 350,000 | After A episode 28 | 24.34 | 85.86 | 27.71 | 89.02 | 59.23 |
| 576,000 | End A | 25.01 | 86.49 | 27.71 | 89.02 | 59.23 |
| 576,500 | First D on return | 86.34 | 86.30 | 88.62 | 88.57 | 59.23 |
| 816,000 | End D | 86.19 | 86.22 | 87.97 | 87.98 | 59.23 |

The four visit ends averaged 71.05% joint for Spread and 86.43% for Guard, a gain of 15.38 points. Spread fell short at eight readings from 350k through 576k. Guard passed 60% joint, 80% D and 45% food together at every reading from 24k onward. Its separate minima were 61.32%, 87.98% and 53.03%. Both the destructive error and the advance tests passed.

**Access fails separately.** After the very first D episode, the visual lookup sent 866 of 896 A histories to D. Joint was only 3.95%. Selecting by prediction error on the last eight observed frames gave 86.24% using the very same weights. A smaller dip occurred at 336,500 when 247 A histories went to D. That alternative gave 86.25% joint there. After the 469 misplaced updates at 350k, it gave only 24.50% joint. This suffix selector could no longer recover D by choosing among the three forecasts.

## Checks and limits

The audit checks image hashes and keys, exact assignment parity with vm-00290, the common training prefix, idle copies, optimizer state, the disputed updates and open counts. In each test file Key is the primary selector and Auto is the prediction error diagnostic. In the summary those results are called auto and suffix respectively. All 125 tests passed. The closed exam stayed sealed.

These are full predictor copies with separate weights, moments and clocks. The successful rule benefits from long uninterrupted visits. The result cannot establish a safe switching threshold on new orders or rapidly changing inputs.

Use the project CPU and CUDA environments, vm-00222, vm-00241, the vm-00243 Discs tape and vm-00290.

```sh
export OUT="$(mktemp -d)"
make test run CARD=0
```

A clean export of `exp/vm-00291` passed 125 tests. Starting with the saved checkpoints and traces, it reproduced every open forecast file, score, chart and video byte for byte. It also replayed the first 469 updates of each visit in each arm with a separate optimizer. It replayed the entire disputed episode as well. The rest of the training stream was not run twice.

## Next

Keep the two assignment traces fixed and replace full copies by small sets of private parameters. Measure whether the same error is as destructive and how much damage is visible before the return visit.
