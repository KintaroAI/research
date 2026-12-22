# vm-00278 · Can a provisional switch reduce the cost of a false alarm?

**Complete · 2026-12-21.** Source `exp/vm-00278` · [Plan](../tasks/00293-provisional.md) · [Previous experiment](../00277-persistence/README.md) · [Makefile](Makefile)

**A temporary choice saved 170.4 letters on average and won all 128 fresh draws with short, isolated bursts.** It matched the two-win shortcut's time to the first correct prediction at all 6,656 genuine changes. When misleading feedback continued for four or five observations the benefit disappeared. When bursts could overlap real changes the result depended on the pace.

[Watch the same burst last two and four observations](/home/user/data/research/visual-motor-agent/exp_00278/videos/forecast.mp4) · [Chart](/home/user/data/research/visual-motor-agent/exp_00278/images/accuracy.png) · [Summary](/home/user/data/research/visual-motor-agent/exp_00278/summary.json)

![A provisional switch recovers faster after a short burst and has the same cost after four misleading outcomes](images/accuracy.png)

## A forecast can change before the stored choice does

As in vm-00277, two paths give opposite answers to identical R and N inputs. Each is accurate on its own rule. When the selected path predicts the outcome poorly and the other does better, the other path wins. Four requires four consecutive wins before switching. Two can switch after the first two wins if a faint visual strip supports both. Once Two switches, the old path must win again to get back in.

Provisional keeps Four running as its trusted path. On two supported wins it tries the challenger for the next forecast. If the challenger keeps winning, the fourth win confirms the choice. If its streak breaks first, the trusted path immediately resumes on the next forecast. The controller continues evaluating the challenge against the trusted path even while forecasting with the alternative. No pace signal or rule ID enters this decision.

In the video, observations 232–239 of seed 128 have the same underlying rule. After two misleading observations both controllers switch. Provisional loses 16 letters before returning and Two loses 64. Extending the burst to four forces both to commit and both lose 96 letters.

## Comparison

We first repeated the previous 128 draws, matching the earlier controllers' state histories. Then we tested 128 new draws, numbered 128 through 255, with new pair orders, schedules, strips and burst positions. Each stream has 3,072 forecasts (49,152 letters), four alternating periods with two or 24 genuine changes each, 96 bursts and no resets at the boundaries. Each example's full prediction precedes its own feedback. All controllers see the same histories. Scoring uses the underlying answer at future frame seven, even on altered outcomes.

The short condition has 48 doubles and 48 triples. Long keeps those starting positions and extends each burst by two observations, leaving at least six clean examples of separation. That changes both duration and total corruption from 240 to 432 examples. Relocated keeps the original short lengths and noise budget but places bursts independently of the genuine changes within each period. Across all 128 draws, 283 genuine changes fell inside a burst with corrupted feedback on both sides.

| Condition | Two errors | Provisional errors | Frames saved on wrong path | Provisional wins / ties / losses vs Two on letter errors |
|---|---:|---:|---:|---:|
| Earlier schedules | 2,742.0 | 2,548.9 | 635.5 | 127 / 1 / 0 |
| Fresh short | 2,707.4 | 2,537.0 | 559.6 | 128 / 0 / 0 |
| Long | 7,774.8 | 7,774.8 | 0.0 | 0 / 128 / 0 |
| Relocated short | 2,903.4 | 2,877.0 | 76.8 | 70 / 6 / 52 |

### The saving came from recovery

On fresh short bursts Two and Provisional each made 5.84 false switches per stream. They averaged 149.92 wrong forecasts waiting for the first correct prediction after changes and another 2.80 wrong forecasts during bursts. The remaining errors on clean observations fell from 16.48 forecasts to 5.84. Both took 151.14 frames on average to reach the first correct forecast after a change. Both reached it within 100 frames on 1,925 of 6,656 changes.

Provisional spent 66.72 forecasts per stream away from the trusted path before confirmation. These temporary choices corrected 58.08 mistakes that Four would have made and introduced 8.64 new ones. In the long condition every sequence of misleading feedback reached confirmation. No provisional switch rolled back and the paths matched Two throughout.

When bursts were relocated, Provisional saved 83.1 letters in stable periods and lost 56.8 in rapid ones. Its false switches rose to 7.27 per stream against 5.53 for Two. Mean time to the first correct forecast rose from 164.64 to 165.14 frames. The gain of 26.4 letters overall has a paired Monte Carlo standard error of 11.2. This result meets the planned positive mean savings criterion for relocated bursts, with a clear regression on rapid periods.

### Other controls

Adaptive is the previous controller using the last eight completed challenges. Informed knows which periods are rapid and always permits Two there, using Four elsewhere. Shuffled is Provisional with the strip timing permuted. Each number averages 128 draws.

| Policy | Short errors | Short frames wrong | Long errors | Relocated errors |
|---|---:|---:|---:|---:|
| Four | 3,328.0 | 10,924 | 10,240.0 | 3,691.5 |
| Adaptive | 2,731.8 | 8,962 | 7,808.5 | 2,931.2 |
| Informed | 2,631.1 | 8,631 | 8,623.0 | 2,826.9 |
| Provisional | 2,537.0 | 8,310 | 7,774.8 | 2,877.0 |
| Shuffled | 3,500.2 | 11,493 | 9,837.8 | 3,801.5 |

**Decision** — advance the distinction between a temporary prediction and a lasting choice. It met all primary checks including at least 75% wins against Two. It failed the strict savings check for long bursts. The 75% reliable visual strip is synthetic. The silent, stable reference has access to both paths' errors, so this test establishes no reduction in inference cost. The two trained paths stayed fixed. There were no learning assignments or weight updates. Retention under updates remains open.

## Verification and reproduction

[Controller and streams](../dev/provisional_run.py) · [Scoring](../dev/provisional_scores.py) · [Audit](../dev/provisional_check.py) · [Media](../dev/provisional_media.py)

The paired histories, forecasts and opposite outcomes follow the checks in vm-00277. We verified the previously archived controls, reconstructed the temporary paths from consecutive winners and checked costs on every schedule. An independent calculation checked all 9,437,184 route choices and 34,816 draw-level measures. No closed exam data were used.

Use the CPU environment and the vm-00276 and vm-00277 archives. From this directory run

```sh
export OUT="$(mktemp -d)"
make test run
```

A clean export of `exp/vm-00278` passed 44 tests. All result files, the chart and the video reproduced byte for byte.

## Next

Replace the hand-supplied cue with evidence visible inside a history. Let two predictors use its first 16 frames to predict the eight already observed frames that follow. Select the better predictor for the next eight unseen frames using the entire 24-frame history. Try this on the spatial shift, letter substitution and moving Discs worlds before changing how either predictor learns.
