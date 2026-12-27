# 00481 · Can the adapter learn a vertical reversal while retaining the horizontal one?

**Complete · 2026-12-26.** Source `exp/vm-00481` · [Plan](../tasks/00496-second-rule.md) · [Reproduce](Makefile)

**The adapter learned A's vertical reversal by update 338 and kept B's horizontal reversal for all 2,000 updates without replay.** It predicted 28,082 of 28,118 conflicting commands correctly under both rules, matching the frozen model with correct commands supplied. The older rule showed interference in its scores. Its horizontal winning margins shrank by roughly 80%.

[Compare both rules](/home/user/data/research/visual-motor-agent/exp_00481/comparison.html) · [Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00481/videos/forecast.mp4) · [All scores](/home/user/data/research/visual-motor-agent/exp_00481/summary.json)

![Forecasts on matched positions with two different learned reversals](images/accuracy.png)

## Two learned rules

In [vm480](../00480-centered-lamps/README.md) the adapter learned to reverse Left and Right in B. Its original pass-through behavior worked for A by default. Here we loaded those 80 learned weights and changed the rule in A. Both modes now require a reversal.

| Mode | Lit squares | Up sends | Down sends | Left sends | Right sends |
| --- | --- | --- | --- | --- | --- |
| A | Up and Down | Down | Up | Left | Right |
| B | Left and Right | Up | Down | Right | Left |

The lights indicate context, separate from the command being attempted. As in vm480, the adapter subtracts each board's average lamp brightness from all five readings. It adds a learned 4 × 4 adjustment to an identity matrix. The visual encoder sees the original pixels. The adapter supplies one row of continuous scores to the frozen predictor during training. During deployment, the highest score selects a discrete direction inside the predictor. The real world always receives the attempted button.

We trained exclusively on A for 2,000 more updates with a fresh AdamW optimizer and cosine decay from 0.001. We reused seed 49201, the same 1,024 training layouts, 192 roots per update, attempted commands and four-step latent loss. The simulator supplied the consequences under A's new vertical rule. The frozen vision, movement predictor, route estimator and stored responses to physical movements came from the same pipeline as vm480. There was no B replay, mapping supervision, route target or reward in the updates. We evaluated 288 disjoint open layouts after training. The closed exam stayed sealed.

## What counts as retention?

We rescored the starting checkpoint with A's new simulator. A conflict is a state and attempted button for which the two modes produce different real boards. A direction blocked both ways yields no conflict. There are 14,086 vertical and 14,032 horizontal conflicts on the 7,962 reachable states. The older test counted only the horizontal set. A jointly correct pair requires the right cursor, target and walls in both modes for the same state and command. We read the fourth decoded frame. The command map itself is checked at every update.

| A updates | A vertical / 14,086 | B horizontal / 14,032 | A correct / 28,118 | B correct / 28,118 | Joint / 28,118 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Starting vm480 | 0 | 14,015 | 14,022 | 28,099 | 14,005 |
| 100 | 0 | 14,015 | 14,022 | 28,099 | 14,005 |
| 500 | 14,079 | 14,015 | 28,101 | 28,099 | 28,082 |
| 2,000 | 14,079 | 14,015 | 28,101 | 28,099 | 28,082 |
| Correct mappings supplied | 14,079 | 14,015 | 28,101 | 28,099 | 28,082 |

On A, Up began sending Down at update 326. Both vertical buttons sent Down for twelve updates. At 338, Down started sending Up. Both modes then had the correct four-command map at all 1,663 recorded steps from 338 through 2,000. Every B command kept its original meaning throughout.

A horizontal stayed at 14,022/14,032 and B vertical at 14,084/14,086 across all four snapshots. Final accuracy reached 99.94% in A and 99.93% in B. Joint accuracy improved from 49.81% to 99.87%, clearing the 95% paired and 99% per-mode criteria. The final predictions matched the correct-mapping reference, including the same 36 joint misses. These are decoded board outcomes, separate from the adapter's direction choices.

## Did the old rule weaken?

Yes, by one measure. A margin is the score for the correct direction minus the highest competing score. A negative number means a different direction won. The adapter uses raw scores to select a direction.

| A updates | A Up | A Down | B Left | B Right |
| --- | ---: | ---: | ---: | ---: |
| 0 | −0.957 | −0.960 | 0.893 | 0.895 |
| 100 | −0.591 | −0.586 | 0.671 | 0.667 |
| 500 | 0.679 | 0.817 | 0.376 | 0.356 |
| 1,000 | 0.916 | 0.978 | 0.247 | 0.223 |
| 2,000 | 0.975 | 1.000 | 0.197 | 0.180 |

The winning margins for B's Left and Right shrank by 78% and 80%. The smallest margin remained positive at 0.180 when rounded. Training on A therefore changed the scores backing B's learned reversal substantially, even though the directions stayed correct. We have no evidence here about whether continued training would eventually change those directions.

The two cues still use disjoint bright pairs. On each A example the two bright inputs are identical to each other and the three dim inputs are identical to each other. The fresh optimizer therefore applies equal gradient-driven adjustments within each group. As in vm480, their effect on the other cue is reversed and scaled by two thirds. Here that relation applies to the **new adjustments**, since the two modes already started with different learned scores. To check this we subtracted the initial adjustment from identity multiplied by the cumulative AdamW decay factor at each update. The largest difference between the remaining change in B and minus two thirds of the change in A was below 0.000004 over all 2,001 saved states. This coupling let A training erode B's horizontal margins.

## Navigation

The four-step planner searched 256 paths, issued one move and observed the real board. A supplied rule clicked on visible overlap within the 32-decision limit. A stall is one blocked movement. We used the original frozen route estimator throughout.

| Mode | Checkpoint | Solved / 288 | Shortest | Timeouts | Stalls | Decisions |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A | Start | 0 | 0 | 288 | 7,961 | 9,216 |
| A | Final | 45 | 45 | 243 | 4,245 | 8,404 |
| B | Start | 34 | 33 | 254 | 5,108 | 8,602 |
| B | Final | 34 | 33 | 254 | 5,108 | 8,602 |

A gained 45 solves and lost none. B gained and lost none. Every saved final plan, action and trajectory matched the supplied-mapping reference in both modes. This isolates a successful command translation from the still limited ability to navigate. The result covers one seed, one switch, two specific cues and two rules that reverse different axes.

## Reproduction

Run `make test run OUT=/tmp/vm481-copy` here with vm451, vm465, vm469, vm476 and vm480 available. The first process evaluates the supplied and starting mappings under the new controls. A second process trains the adapter and measures the result. The separate processes keep the planner's precision settings out of training. [Experiment code](../dev/navsecond.py) · [Adapter](../dev/navadapter.py) · [Independent CPU checks](../dev/navsecond_verify.py) · [Configuration](/home/user/data/research/visual-motor-agent/exp_00481/config.json) · [All weights and scores](/home/user/data/research/visual-motor-agent/exp_00481/training.npz) · [Baseline](/home/user/data/research/visual-motor-agent/exp_00481/baseline/summary.json) · [Hashes](/home/user/data/research/visual-motor-agent/exp_00481/SHA256RESULT)

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00481/tag-verification.log) passed 139 tests, the media tests and independent CPU checks. It reproduced the experiment, scores, viewer, chart and video byte for byte.

## Next

Continue A alone for longer and watch B's horizontal margins. Since the cosine schedule has ended, restart optimization explicitly and track when a correct direction first changes, if it does. This would test whether the margins settle above zero or the behavior eventually fails.
