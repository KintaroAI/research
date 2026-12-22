# vm-00362 · Earlier motion learning after a shuffled movie

**Complete · 2026-12-22.** Source `exp/vm-00362` · [Plan](../tasks/00377-sooner.md) · [Matched input and router](../dev/sooner_route.py) · [Trainer](../dev/recover_train.py) · [Evaluation](../dev/recover_eval.py) · [Audit](../dev/sooner_check.py) · [Makefile](Makefile)

**The faster rule let Breakout training start 384 ticks earlier. It still missed the 500-tick target.** The wait fell from 1,067 to 683 chronological observations. The largest measured live paddle advantage was 6.54 points. It shrank to 0.49 points by the end. No shuffled or mixed weight update became permanent.

[Compare the two motion runs](/home/user/data/research/visual-motor-agent/exp_00362/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00362/summary.json)

![Earlier admission and the subsequent live and confirmed predictions](images/accuracy.png)

[Read the full research summary](SESSION.md) · [Browse the local movies and charts](/home/user/data/research/visual-motor-agent/exp_00362/router-v1.html)

## Matched input and training

We used the exact initial state and observations from [vm-00360](../00360-recover/README.md). First come 4,096 frames of shuffled eight-frame clips. Then the next 6,000 frames play in chronological order. Vision, shared matrices and the reference are frozen. Neither a switch label nor a replay buffer tells the learner what to do. Both arms can refuse writes and continue to make forecasts.

For a block of 32 high-error refusals to use the distance exception, the average unit signature must have length at least 0.50. Its highest cosine with an occupied key must be below 0.50, and the length must be at least twice that cosine. Two such blocks must qualify in succession, including a continuity check. A separate strict consistency test can allocate on a single block.

Only the continuity check changed. On the same final 24 images per block we measured the largest one-tick mean absolute pixel change and the average eight-tick change. The earlier rule compared twice the peak with the eight-tick mean. The new rule requires the peak itself to be strictly smaller. [vm-00361](../00361-arrivals/README.md) applied the same choice to eight paired recordings with identical initial E contexts. Here the model must wait through 4,096 shuffled ticks before chronological motion begins.

## Why admission still took 683 ticks

During the shuffled prelude, three isolated blocks would have qualified at ticks 395, 2,859 and 3,659. Each failed to repeat. On the ordered portion, all 14 complete tests with entirely chronological histories by tick 500 passed the distance check. Only two of those 14 passed the continuity check, at 331 and 459. They were separated by failures. At 107 the two changes tied at 0.45898 on the 0–255 scale. The first consecutive passes ended at ordered ticks 651 and 683.

The writer selections and training inputs through total tick 4,778 remained unchanged. The new rule released at 4,779, compared with 5,163 for the original. Both moved A and Discs to the frozen predictor, then reset the freed specialist to the original base parameters, optimizer moments and clock. Breakout learning started on the release tick.

## Actual forecasts

Paddle scores are percentages within two pixels on 1,024 histories, eight ticks ahead. The difference is in percentage points. Ball hits are out of 1,005. The last three columns show the faster arm.

| Tick | Ordered ticks | Strict paddle | Relaxed paddle | Gain | A+D | Food | Ball hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 4.59 | 4.59 | 0.00 | 86.28 | 57.76 | 0 |
| 500 | 0 | 4.59 | 4.59 | 0.00 | 86.28 | 57.76 | 0 |
| 3,000 | 0 | 4.59 | 4.59 | 0.00 | 86.28 | 57.76 | 0 |
| 4,096 | 0 | 4.59 | 4.59 | 0.00 | 86.28 | 57.76 | 0 |
| 4,596 | 500 | 4.59 | 4.59 | 0.00 | 86.28 | 57.76 | 0 |
| 6,000 | 1,904 | 43.65 | 50.20 | 6.54 | 86.19 | 55.91 | 1 |
| 7,096 | 3,000 | 69.63 | 70.70 | 1.07 | 86.19 | 55.91 | 1 |
| 10,096 | 6,000 | 71.09 | 71.58 | 0.49 | 86.19 | 55.91 | 0 |

At the end, live paddle rose from 728 to 733 hits. Committed paddle rose from 727 to 737 hits, or 71.00% to 71.97%. D ended at 89.42%, E at 89.29%, food at 55.91% and poison at 61.62% on both paths. Both passed all final score floors. Neither scored a ball hit on the final reading. Copying the last frame gave six ball hits.

Of 5,318 chronological writes, 5,280 were retained and 38 were still live. The original arm retained 4,896. Neither arm committed a step on scrambled or mixed histories. Both left 11 mixed observations in the old E key. The separate [key protection policy](../00357-presplit/README.md) was not included here.

## Checks and interpretation

Before training we audited the entire proposed schedule for premature release and harmful permanent steps. After training the checker reconstructed all observations and decisions, checked the original control, state histories, rates and open forecasts and independently recalculated every one of the 5,329 optimizer steps. The extra 16 padding images were excluded. No complete training history matched an open query. All 227 tests passed. The closed exam stayed sealed.

This is a partial result on one known transition. The speed gain is clear on that recording. Five extra final paddle hits do not establish a reliable accuracy gain. The two-block requirement prevented three opportunities to make an early mistake. It gives no guarantee against longer bursts of apparently coherent noise.

From this directory with the project environments and archives vm-00222, vm-00241, vm-00290, vm-00300, vm-00318, vm-00320, vm-00332, vm-00336, vm-00353, vm-00356 and vm-00360, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

The generated router-v1.html gallery uses relative paths to the other local experiment archives. The trial itself needs only the listed dependencies.

A clean export of `exp/vm-00362` matched the source manifest and passed 227 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Hold this threshold fixed on a fresh transition. Test short and long disturbances and measure time to the first useful forecast. Check whether delayed routing-key updates preserve the gains before combining the policies.
