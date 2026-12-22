# vm-00298 · Compare a new input with the spread of past inputs

**Complete · 2026-12-22.** Source `exp/vm-00298` · [Plan](../tasks/00313-radius.md) · [Films](../dev/radius_inputs.py) · [Routing](../dev/radius_run.py) · [Measures](../dev/radius_scores.py) · [Checks](../dev/radius_check.py) · [Makefile](Makefile)

**Accounting for each group's spread removed 265 routing errors on the new films.** Radius sent all 134,778 single-world examples to the intended slots. It made 58 more changes than Guard and took longer to recognize D. This is a test of selecting among mature contexts with no learning.

[Watch the switches](/home/user/data/research/visual-motor-agent/exp_00298/videos/route.mp4) · [Counts and latencies by film](/home/user/data/research/visual-motor-agent/exp_00298/summary.json)

![Selection errors, recovery and a disagreement between Guard and Radius](images/accuracy.png)

## Why revisit a perfect result?

[vm-00296](../00296-handoffs/README.md) routed every pure window correctly across eight board orbits. In the 32 additional films from [vm-00297](../00297-transitions/README.md), four orbits exposed errors. Guard sent 777 A examples to D, including one streak of 81. Simply dropping its preference for the previous choice still missed 394. We used those films for development and generated 64 more for this test.

The frozen visual encoder gives each 24-frame history a unit vector of correlations between adjacent clips. Each slot stores a sum of vectors and a count. Its unit center is the normalized sum. If a new vector has cosine c with the center, its distance is d = 1 − c. The slot's mean training distance is r = 1 − norm(sum) / count. From the same [Guard sums](../00291-writers/README.md) the radii were 0.01521 for D, 0.12437 for Discs and 0.22657 for A. An observation near the midpoint can be typical of A and far outside D's usual range.

**Radius** minimizes m × (d / r + ln r), where m is the unweighted mean radius. This has the form of a spherical Gaussian cost with an allowance for how concentrated each group is. The coordinates are correlated and the score is a heuristic. The factor m recovers Guard's scale for equal radii. Both stay with the previous slot within 0.05 of the best cost. **Ratio** leaves off the logarithm. **Nearest** uses the smallest raw distance with no preference.

## Independent films

Both groups use 32 fresh 3,000-frame letter streams with a hidden A/D change every 8–16 actions. The board carries through those changes. In Three, insert 500 frames from a passive Discs recording at the first rule change at or after frame index 1,200. These cuts do not reset the chooser. Each 32-frame window votes on its 24th frame. A pure example has just one world and rule throughout the full window.

| Films | Policy | Wrong pure | Worst run | Choice changes | Recovered by 31 | Median delay |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Rapid | Guard | 265 | 81 | 1,109 | 1,112 / 1,127 | 9 |
| Rapid | Radius | 0 | 0 | 1,138 | 1,119 / 1,127 | 12 |
| Rapid | Ratio | 29,696 | 81 | 0 | 560 / 1,127 | 0 |
| Rapid | Nearest | 194 | 68 | 1,623 | 1,112 / 1,127 | 8 |
| Three | Guard | 0 | 0 | 1,194 | 1,175 / 1,182 | 9 |
| Three | Radius | 0 | 0 | 1,223 | 1,174 / 1,182 | 15 |
| Three | Ratio | 29,415 | 85 | 65 | 602 / 1,182 | 0 |
| Three | Nearest | 0 | 0 | 1,672 | 1,176 / 1,182 | 8 |

Recovery starts at the first of eight consecutive correct decisions from a true change. The medians omit unresolved changes. Those remain in the denominator. Extending the deadline to 100 frames added no recoveries on the fresh films.

**Radius passed the plan.** It more than halved pooled pure errors, exceeded 99% for each represented rule, stayed below the eight-error limit and cleared 95% recovery by 31 frames per group. All 265 Guard mistakes occurred on three Rapid boards, all A sent to D. In Three both methods routed all 15,008 pure Discs windows correctly. With the logarithm removed, almost every pure D decision went to A. Dividing by a wider radius makes that slot cheap on a large range of inputs.

**Delay depends on direction.** Grouping the recorded recoveries by destination, Radius had a median of one frame to settle on A and 15 on D in both fresh groups. Guard took eight and nine respectively. On entering Discs, Radius took 19 versus 16. The extra changes and uneven response matter for training. On Rapid, Radius sent 24,634 of 34,755 mixed examples to A, compared with Guard's 16,420. The effect of these updates remains open.

## Limits and checks

The old 32 films are excluded from the decision. Radius also fixed the 777 development errors. The fresh films cover 64 new board orbits with the same two rules and cadence. Motion uses disjoint segments from one seed. Scores on adjacent windows are related and the errors concentrate on a few boards. No evidence here establishes how to find the initial clusters, or whether training on the proposed examples preserves the skills.

The checker independently reconstructed the prior decisions and the new inputs, including the motion tape, re-encoded the 64 new films, and checked all decision traces and counts. All 55 tests passed after correcting a test case in which Ratio's improvement was only 0.035, below the 0.05 allowance. The closed exam stayed sealed. Use the project CPU environment with the vm-00222, vm-00290, vm-00291 and vm-00297 archives.

```sh
export OUT="$(mktemp -d)"
make test run
```

An independent run from a clean source tree reproduced every result file, chart and video byte for byte. The plan, Makefile and complete development tree matched the subsequent export of `exp/vm-00298`. That export passed 55 tests and reproduced the media again.

## Next

Train the same contexts on exactly the same films and change only the routing metric. Separate the effect of removing mistakes on pure A windows from the change in where mixed windows go.
