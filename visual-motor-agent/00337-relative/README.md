# vm-00337 · Let a clear winner learn

**Complete · 2026-12-22.** Source `exp/vm-00337` · [Plan](../tasks/00352-relative.md) · [Admission and prediction](../dev/relative_route.py) · [Training](../dev/cede_train.py) · [Forecasts](../dev/cede_eval.py) · [Regression checks](../dev/relative_audit.py) · [Verification](../dev/relative_check.py) · [Makefile](Makefile)

**The same three adjustable slots now learned the paddle while retaining the four prior scores above their floors.** Paddle accuracy reached 71.09% at 6k and 73.44% at 48k. The ball still failed. The frozen base now answers for two old skills, which cannot keep learning.

[Watch refusal, release and paddle learning](/home/user/data/research/visual-motor-agent/exp_00337/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00337/summary.json)

![Effect of the relative match rule on writing and retrieval](images/accuracy.png)

## One added condition

We repeated [vm-00336](../00336-cede/README.md) from the same vm-00332 Empty state, on the same 48k Breakout stream, with the same 6k stopping test. This time a high-error key that falls short of its own cutoff can still win. Its cosine must reach 0.50 and at least twice the strongest other occupied key's cosine. All competing keys count, including the familiar ones. Writing still requires the reference error class to match. We apply the same exception when choosing a predictor.

We selected this rule after inspecting failures on this recording. It measures separation in cosine units. A twofold ratio is a heuristic and has no probability interpretation. Both arms kept the original 32-proposal wait, one pending copy, delayed promotion by 32 updates and inherited AdamW with a 0.00030 rate. The learner receives no labels, boundary flags, past examples or generated rehearsal.

Full refuses further allocations. Cede releases the private slot shared by two familiar visual keys after 32 consecutive rejected high-error requests. It combines those keys and assigns the frozen reference to them, then reinitializes the released vector and optimizer from vm-00241. Both arms still have three adjustable private vectors, four key sums and the same shared backbone. Cede now has four possible predictions including the reference. The two reference moments needed at reset cost 126,464 bytes in single precision if kept in memory, in addition to a clock. This run used the saved base checkpoint.

## Which part helped?

The release again occurred at tick 43. The first 74 key decisions agreed with the previous run. At 6k the additional condition directly admitted 1,031 observations. Keeping a continuous streak also changed the key center and enabled many further updates. The number of permanent Breakout updates rose from 64 to 5,920.

| 6k comparison | Paddle hits of 1,024 | Paddle % |
| --- | ---: | ---: |
| Earlier writer and earlier reader | 168 | 16.41 |
| Earlier weights, new slot forced | 329 | 32.13 |
| New writer and new centers, earlier read rule | 673 | 65.72 |
| New writer and new centers, relative read rule | 728 | 71.09 |

Rerunning just the reader on the newly trained bank changed 92 Breakout assignments and gained 55 paddle hits. Most of the improvement required a different training trajectory or different key centers. The poor earlier forced result rules out fixing this only by selecting that specialist more often.

## Open scores

All object hits below use the +8 frame and a two-pixel tolerance. Copying the final observed image scored 273 paddles and six balls. Full stayed at 47 paddles with no pure updates. The old reader column applies the original cutoff to the same new checkpoints.

| Tick | Full paddle % | Cede old reader % | Cede paddle % | Ball hits of 1,005 | Permanent updates | Admitted by exception |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 4.59 | 4.59 | 4.59 | 0 | 0 | 0 |
| 500 | 4.59 | 31.84 | 34.67 | 0 | 416 | 78 |
| 3,000 | 4.59 | 68.95 | 75.39 | 0 | 2912 | 528 |
| 6,000 | 4.59 | 65.72 | 71.09 | 0 | 5920 | 1031 |
| 12,000 | 4.59 | 71.97 | 79.00 | 0 | 11904 | 1732 |
| 24,000 | 4.59 | 66.70 | 72.85 | 0 | 23904 | 3127 |
| 28,000 | 4.59 | 68.16 | 74.80 | 0 | 27904 | 3690 |
| 32,000 | 4.59 | 66.60 | 72.36 | 1 | 31904 | 4360 |
| 36,000 | 4.59 | 73.14 | 80.08 | 0 | 35904 | 5097 |
| 40,000 | 4.59 | 72.17 | 79.10 | 0 | 39904 | 5301 |
| 44,000 | 4.59 | 65.14 | 70.90 | 1 | 43904 | 5744 |
| 48,000 | 4.59 | 66.70 | 73.44 | 0 | 47904 | 6045 |

Cede met 70% paddle at every late reading from 24k to 48k, with a minimum of 70.90%. It never gained two points on the ball over copying and opening. At 48k it missed the ball entirely in 975 forecasts and localized none correctly. The outcome is partial acquisition of Breakout.

| Checkpoint | A | D | E | A+D | Food | Poison |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Opening | 88.52 | 89.42 | 88.43 | 86.28 | 57.76 | 63.23 |
| Full 48k | 88.52 | 89.42 | 89.29 | 86.28 | 57.76 | 63.23 |
| Cede 48k | 88.09 | 89.42 | 89.29 | 86.19 | 55.91 | 61.62 |

A+D, D, E and food exceeded 60%, 80%, 80% and 45% at all seven late readings. Moving to the base cost 1.86 points of food and 1.61 points of poison relative to Full. Both arms discarded all eleven mixed E updates. The E score increased slightly when the live opening state rolled back. Cede applied 47,958 pure updates, leaving 54 provisional at the final reading. No D or E specialist absorbed permanent Breakout updates.

## Safety checks and limits

[The regression audit](/home/user/data/research/visual-motor-agent/exp_00337/safety.json) compared decisions without retraining. At the frozen opening of vm-00323, a common 0.50 floor would admit 47,942 of 47,969 pure E windows. The original adaptive cutoff and its relative extension admitted zero. Under the later 0.05 tolerance both admitted 16. The exception alone added none. In a live 6k reroute, neither adaptive setting produced a D update from the 5,969 pure E windows. The relative exception also changed none of 270,976 prior open read decisions across five schedules from vm-00332 and vm-00333.

These are development regressions. A new observation could resemble a single mature key strongly enough to corrupt it. The stream had no return to old worlds after the release, and the familiar pair could only use its frozen ability. The closed exam stayed sealed.

Both 48k runs replicated the short prefixes. Independent checks recomputed selection and release, checked inherited and committed state, replayed the first 1k and rescored saved forecasts for both readers. All 303 tests passed.

From this directory with the project environments and archives vm-00222, vm-00241, vm-00290, vm-00300, vm-00317, vm-00318, vm-00319, vm-00320, vm-00323, vm-00327, vm-00332, vm-00333 and vm-00336, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

Use END=6000 and a fresh directory for the screen.

A clean export of `exp/vm-00337` matched the source manifest and passed 303 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Return to all five worlds with equal time and balanced directed changes. Compare live predictions against committed weights and count mixed writes that survive.
