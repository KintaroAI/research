# vm-00296 · Can the router follow a rule change on the same board?

**Complete · 2026-12-22.** Source `exp/vm-00296` · [Plan](../tasks/00311-handoffs.md) · [Streams](../dev/handoff_run.py) · [Measures](../dev/handoff_scores.py) · [Independent check](../dev/handoff_check.py) · [Makefile](Makefile)

**Guard changed writers 400 times for 400 hidden rule switches.** It delivered all 72,994 single-rule windows correctly. Nearest also got those right but switched 618 times. The practical risk lies in the other 12,374 examples. They straddled a change, and a learner that updates on every frame would train on all of them.

[Watch the decisions](/home/user/data/research/visual-motor-agent/exp_00296/videos/route.mp4) · [All offsets and board results](/home/user/data/research/visual-motor-agent/exp_00296/summary.json)

![The route and the point at which a training example becomes mixed](images/accuracy.png)

## Test

Keep the final three sums from [vm-00291 Guard](../00291-writers/README.md). They depend only on the first 24 frames of every training episode and the frozen vm-00222 encoder. We recomputed Guard’s assignments and sums from the [vm-00290 input keys](../00290-spread/README.md) and matched vm-00291 exactly. Slot zero had received all D episodes, slot one all Discs episodes and slot two all A episodes. We used this fixed correspondence to score decisions.

Eight new boards each ran three times for 512 actions. A rotates the letters right by one place and D substitutes them without moving. The board carries through a switch. A display lasts seven frames and starts at a random age in the first display. Constant keeps the first rule. Stable changes after 48–80 actions and Rapid after 8–16. Each range is sampled uniformly. We begin counting delay on the first frame produced by the new rule.

Each 32-frame example has 24 visible images and eight future images. On the last visible frame, choose the writer for an update due eight frames later. Nearest takes the highest cosine between an adjacent-clip key and the three sums. Guard stays with its previous choice if it is within 0.05 of the highest score. Hold keeps the first choice. Only the signalled control knows when to drop all examples spanning a change and clear its previous choice. The other policies receive a continuous image sequence.

## Routing results

A recovery requires eight consecutive correct choices. Delay counts to the first of those eight. Each entry under recovery counts successes within 31 frames. Allowing 100 frames left all counts unchanged. Changes count adjacent, unskipped decisions that differ, so a reset in the signalled control contributes no change.

| Policy | Stable pure correct | Rapid pure correct | Stable changes | Rapid changes | Stable recovery | Rapid recovery | Median resolved delay, stable / rapid |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Nearest | 26,575 | 17,963 | 95 | 523 | 60/61 | 338/339 | 8 / 8 |
| Guard | 26,575 | 17,963 | 61 | 339 | 60/61 | 338/339 | 9 / 9 |
| Hold | 13,553 | 9,163 | 0 | 0 | 29/61 | 168/339 | 0 / 0 |
| Signalled | 26,575 | 17,963 | 0 | 0 | 60/61 | 334/339 | 23 / 23 |

All policies got all 28,456 constant decisions right and never changed there. Required accuracy was 99% per rule with at most eight consecutive pure errors and recovery within 31 frames for at least 95% of switches. Guard passed the plan, with no incorrect pure decisions for either rule and 98.36% and 99.71% recovery at the two changing speeds. Its two unresolved runs came at the ends of streams. Each had only 13 decisions available from onset. Guard switched after nine and eight frames respectively, leaving too few decisions to demonstrate eight in a row. Hold's zero delay on returns to its one rule hides the many switches it missed.

| Board | Constant pure | Stable pure | Rapid pure | Guard stable recovery | Guard rapid recovery |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 3,554 | 3,337 | 2,159 | 7/7 | 45/45 |
| 1 | 3,559 | 3,311 | 2,260 | 8/8 | 42/42 |
| 2 | 3,558 | 3,310 | 2,228 | 8/8 | 43/43 |
| 3 | 3,558 | 3,320 | 2,287 | 7/8 | 41/41 |
| 4 | 3,554 | 3,337 | 2,262 | 7/7 | 41/42 |
| 5 | 3,560 | 3,312 | 2,196 | 8/8 | 44/44 |
| 6 | 3,558 | 3,341 | 2,318 | 7/7 | 40/40 |
| 7 | 3,555 | 3,307 | 2,253 | 8/8 | 42/42 |

## The update problem

A change can affect the last eight frames of a training example before the decision has any evidence of it. It then takes 23 more frames before the whole visible input has changed over. With Rapid, 10,493 of 28,456 examples (36.87%) contained a change. Guard sent 5,597 to D and 4,896 to A. With Stable, it sent 997 to D and 884 to A. None went to Discs. The summary gives counts at all 31 offsets by destination. Only Signalled discarded mixed windows.

This test held the visual keys fixed. It measured routing alone, without predictions, learning or recruitment. It used eight orbits, one familiar clock, regular changes of the board contents and no live motion. The windows overlap heavily. They should not be treated as independent trials.

## Checks

The verifier reconstructed all frames and input hashes, recomputed the 85,368 sets of cosine scores using deduplicated four-frame clips, compared a sample of whole histories, and recounted every decision and recovery. The 32 tests passed after correcting a unit test that had expected even Nearest to stay put on a small advantage. The closed exam stayed sealed. Reproduce on CPU with the project environment and the three source archives.

```sh
export OUT="$(mktemp -d)"
make test run
```

A clean export of `exp/vm-00296` passed 40 tests. All result files, the chart and the video reproduced byte for byte.

## Next

Apply the proposed updates on new Rapid films and compare retention with skipping the transition examples. A count-matched random control can separate the effect of fewer updates from the effect of their content.
