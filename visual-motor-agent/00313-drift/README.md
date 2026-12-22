# vm-00313 · Changing speed and rule in the same sequence

**Complete · 2026-12-22.** Source `exp/vm-00313` · [Plan](../tasks/00328-drift.md) · [Recordings](../dev/drift_inputs.py) · [Assignments](../dev/drift_run.py) · [Checks](../dev/drift_check.py) · [Makefile](Makefile)

**Under a changing display clock, using a familiar speed for the recognition probe cut the number of pure examples sent to the wrong writer from 13,305 to 10 out of 42,693 in the A-first order.** Reusing that view for the visual key too brought the count to seven. Both versions passed from all three starts, including at the original speed. This tests assignment with frozen predictors. No neural updates were applied.

[Watch the two clocks and active slots side by side](/home/user/data/research/visual-motor-agent/exp_00313/videos/route.mp4) · [Counts and timings](/home/user/data/research/visual-motor-agent/exp_00313/summary.json)

![Active writers, assignment errors and recovery on the two clocks](images/accuracy.png)

## A clock change inside a continuous recording

We replayed [the same 48k recording](../00309-entry/README.md) under a new clock. A shifts a board of letters, D substitutes them. The rule sometimes lasted 48–80 actions, sometimes 8–16. In each 2,500-frame stretch of letters we held the first and last two boards on the old seven-tick schedule. For each interior triple of boards we randomly permuted display durations of five, seven and nine. The order of the boards, the total time, initial age and subsequent 500 motion frames stayed fixed. We rotated each recording to begin on A, D or Discs. These are three overlapping views of the same material.

At every tick from 38 on, the writer gets a proposal for the latest 32-frame example. A spare can start receiving assignments immediately. Only after 32 consecutive requests does it acquire a permanent center. No labels or boundaries reach this decision.

- **Live** uses the actual 24 input frames to form a key and the original predictor's error on the next eight observed frames as a familiarity signal.
- **Probe** changes only that signal. The last five runs of identical pictures in 38 observations are shown for 6, 7, 7, 7 and 5 frames. If there are too few runs or any inner run is shorter than four, use Live.
- **Aligned** uses the changed view to form the key too. As in [vm-00312](../00312-aligned/README.md), all final open lookups use the ordinary 24 real frames.

For the A-first order, 39,655 regular and 39,653 jittered windows qualified for retiming. The same five source indices occurred repeatedly. The respective counts of distinct tuples were 5,679 and 5,680. The cache stores one frozen result per tuple, with 5,681 tuples for all rotations of each clock together. Only observations available by that decision were used.

## Where the signal went

Choose one permutation of slots for each entire run to maximize assignments to the intended world on pure examples. Each row below contains counts from A, D and Discs starts in that order. Pure requires one world throughout the actual 32 frames. The longer check includes the six earlier observations used in retiming. Mixed counts compare the slot with the world at the last frame. That is a descriptive reference for transitions.

| Clock and method | Wrong pure, of 42,693 | Wrong pure over 38, of 41,679 | Mixed disagreements, of 5,270 | Longest pure error streak |
| --- | ---: | ---: | ---: | ---: |
| Regular Live | 7 / 7 / 7 | 7 / 7 / 7 | 887 / 914 / 904 | 2 / 2 / 2 |
| Regular Probe | 7 / 7 / 7 | 7 / 7 / 7 | 524 / 544 / 534 | 2 / 2 / 2 |
| Regular Aligned | 7 / 7 / 7 | 7 / 7 / 7 | 524 / 544 / 534 | 2 / 2 / 2 |
| Jitter Live | 13,305 / 12,749 / 12,683 | 12,957 / 12,395 / 12,342 | 2,328 / 2,294 / 2,254 | 517 / 62 / 26 |
| Jitter Probe | 10 / 8 / 7 | 10 / 8 / 7 | 523 / 542 / 532 | 2 / 2 / 2 |
| Jitter Aligned | 7 / 7 / 7 | 7 / 7 / 7 | 520 / 540 / 530 | 2 / 2 / 2 |

Under jitter the Live reader missed **all 896 open A histories** at each start. Probe identified 892 and Aligned 893. All three identified all 896 D and 1,024 motion histories. With the regular clock they each identified 893 A histories, all D and all motion.

## How soon did the writer switch?

A recovery is the first tick of eight consecutive correct assignments after a change. With jitter, Live recovered within 31 ticks on 138 of 241 changes into stable stretches, 126 of 222 into rapid stretches and all 47 into motion, counting the three rotations together. In 76 stable and 87 rapid stretches it never reached eight consecutive correct choices.

Both retimed methods recovered within 31 ticks on **all 510** changes with either clock. Under jitter the median delays into stable, rapid and motion stretches were zero, zero and 22 ticks, with maxima of 29, 26 and 23. A zero means that the first frame showing the new action could already influence the writer. There is no advance prediction of the change. Neither method had an apparent fast recovery followed by a complete miss on pure examples.

Both passed the 99% per-world assignment, eight-error streak, 95% timely recovery and 95% open identification criteria. Both more than halved the jitter errors. The planned preference is Probe because the writer can keep its ordinary visual representation. Aligned made four fewer pure mistakes summed over the three jitter starts and had the strongest result on separate observations in vm-00312.

## Checks and limits

The audit binds the earlier control to its recorded hashes, reconstructs the timing and frames, recomputes new encoded inputs and forecasts, checks each assignment, and recounts every outcome. Regular Live reproduced the original provisional policy exactly. All 111 tests passed. The closed exam stayed sealed.

Exact repeats, one known training cadence and the same recording make this a timing test. It does not establish prediction of irregular future durations or retention after learning from these assignments. In particular the 5,270 mixed windows in each run could still cause interference.

Use the project CPU environment with the vm-00222, vm-00241, vm-00290, vm-00300 and vm-00309 archives.

```sh
export OUT="$(mktemp -d)"
make test run
```

A clean export of `exp/vm-00313` matched the source manifest and passed 111 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Measure whether better assignments on mixed windows preserve learning. Separate the effect of suppressing updates from the choice of which examples to suppress.
