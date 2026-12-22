# vm-00360 · Motion can be learned after refusal, with a long wait

**Complete · 2026-12-22.** Source `exp/vm-00360` · [Plan](../tasks/00375-recover.md) · [Stream](../dev/recover_inputs.py) · [Router](../dev/recover_route.py) · [Trainer](../dev/recover_train.py) · [Reader](../dev/recover_eval.py) · [Checks](../dev/recover_check.py) · [Makefile](Makefile)

**The router saved the slot through the shuffled movie and then learned the paddle. It missed the timing target.** It took 1,067 chronological ticks to release a slot, more than twice the planned 500. Paddle accuracy reached 71.09% live and 71.00% with only confirmed weights. Neither reader predicted the ball reliably.

[Watch the transition and forecasts](/home/user/data/research/visual-motor-agent/exp_00360/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00360/summary.json)

![Ordered motion after shuffled clips with uninterrupted training](images/accuracy.png)

## One uninterrupted life

We resumed [vm-00332](../00332-fresh/README.md) with all three adjustable specialists occupied. The first 4,096 incoming frames were the shuffled groups from [vm-00356](../00356-smooth/README.md). We followed them with the next 6,000 chronological images from the same movie, with no repeats of source positions and no reset or transition signal. Every training example was the most recently completed history. Vision and shared matrices stayed frozen.

The [two-block rule](../00359-twice/README.md) kept the original single-block consistency criterion. To qualify instead via the distance exception, the block had to be isolated and twice its largest one-tick pixel change had to be smaller than the average eight-tick change. Two consecutive qualifying blocks were required for that exception.

- A first promising block in the shuffled stream ended at 2,859. The next failed at 2,891, protecting the last slot.
- During chronological motion the first promising block ended at 5,067 and the next also failed. Consecutive blocks ending at 5,131 and 5,163 passed. Both used only chronological motion.
- Release moved A and Discs to the fixed predictor and initialized their former adjustable slot from its weights and optimizer. Breakout took 4,934 steps. Of these, 4,896 were permanent at the end and 38 were still live.

All 4,065 purely shuffled windows were refused. The first 11 mixed windows at the start had been provisionally assigned to E. Those steps rolled back, but the 11 signatures remained in its key. We used the original immediate key updates to keep the motion test comparable. The [pre-recruitment guard](../00357-presplit/README.md) was assessed separately.

## Open scores

Paddle is percentage within two pixels at eight ticks on 1,024 histories. Ball counts hits in 1,005 eligible cases. Other scores are percentages.

| Total ticks | Ordered | A+D | D | E | Food | Poison | Paddle | Ball hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 86.28 | 89.42 | 88.43 | 57.76 | 63.23 | 4.59 | 0 |
| 500 | 0 | 86.28 | 89.42 | 89.29 | 57.76 | 63.23 | 4.59 | 0 |
| 3,000 | 0 | 86.28 | 89.42 | 89.29 | 57.76 | 63.23 | 4.59 | 0 |
| 4,096 | 0 | 86.28 | 89.42 | 89.29 | 57.76 | 63.23 | 4.59 | 0 |
| 4,596 | 500 | 86.28 | 89.42 | 89.29 | 57.76 | 63.23 | 4.59 | 0 |
| 6,000 | 1904 | 86.19 | 89.42 | 89.29 | 55.91 | 61.62 | 43.65 | 1 |
| 7,096 | 3000 | 86.19 | 89.42 | 89.29 | 55.91 | 61.62 | 69.63 | 1 |
| 10,096 | 6000 | 86.19 | 89.42 | 89.29 | 55.91 | 61.62 | 71.09 | 0 |

At 6,000 ordered exposures the working model scored 728 paddle hits within two pixels, and the permanent copy scored 727. Both cleared the score floors, including retention on all four earlier measures. Neither scored a ball hit. The previous [vm-00353](../00353-isolate/README.md) reached the same 728 live hits after 6,000 ordered observations from a stretch starting 4,096 frames earlier, so that is context only. The shared A and Discs predictor fell from 57.76% to 55.91% on food when the bank released its private slot.

## Verification and limits

The initial decisions matched the vm-00359 shuffled control. We recomputed the observations, checked the join, excluded 16 extra alignment frames and found no exact overlap with the open histories. The independent audit reproduced the choices and optimizer state and replayed all 4,945 actual updates. The check used replay only for verification. All 210 tests passed. The closed exam stayed sealed.

This is one arrival, chosen after observing the earlier shuffle. It demonstrates recovery under this ordering but fails the speed criterion and says little about object tracking beyond the paddle.

From this directory with the project environments and archives vm-00222, vm-00241, vm-00290, vm-00300, vm-00318, vm-00320, vm-00332, vm-00336, vm-00353, vm-00356 and vm-00359, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

The routing screen runs before any optimization.

A clean export of `exp/vm-00360` matched the source manifest and passed 210 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Compare the two-block rule across multiple chronological and scrambled arrivals. Test whether relaxing the peak criterion reduces delay without spending the slot on noise.
