# vm-00302 · How much better must a new writer be?

**Complete · 2026-12-22.** Source `exp/vm-00302` · [Plan](../tasks/00317-reorder.md) · [Learning](../dev/reorder_train.py) · [Readout](../dev/reorder_eval.py) · [Audit](../dev/reorder_check.py) · [Makefile](Makefile)

**A 25% switching margin cut writer changes from 66 to seven. It gave no accuracy gain.** All three policies passed every required reading. Mean joint accuracy across the last four visits was 86.74% without a margin, 86.22% with 25% and 86.36% with 50%. Both margins missed the required ten-point improvement.

[Watch the decisions and forecasts](/home/user/data/research/visual-motor-agent/exp_00302/videos/forecast.mp4) · [All readings and offers at visit changes](/home/user/data/research/visual-motor-agent/exp_00302/summary.json)

![Scores, writer assignments and the first encounter with D](images/accuracy.png)

## What changed

We took the writer rules from [vm-00285](../00285-margin/README.md) to the A-first sequence of [vm-00293](../00293-surprise/README.md). One stream, 816,000 ticks, three full copies of vm-00241 at 960k with separate optimizer states and frozen vm-00222 vision. The visits were A for 240k, D for 96k, Discs for 240k, A for 120k and D for 120k. We reused the letter boards and seed 2 motion tape from vm-00293. There was no replay.

Every 500-tick episode had a known start. Each copy predicted observations 17–24 from 1–16. We summed mean squared error in latent space and pixels. **Three** selected the lowest error, breaking ties by copy order. **Quarter** required a reduction greater than 25% to take over from the previous writer. **Half** required more than 50%. The chosen copy received all 469 updates. The writer had no access to world identity or visit changes.

At each open test every policy independently selected the lowest-error copy on the visible suffix of each 24-frame history. Only the selected forecast counted. We scored A and D at +7 over 14,336 letters per rule. Joint required both answers right at the 13,349 positions where the correct letters differ. Food and poison each used 2,048 targets within two pixels at +8.

## What happened inside the copies

**Quarter and Half lost A in the first copy.** On the first D episode that copy had the lowest error, 0.22017 against 0.22388 in each spare. Both methods gave it D. In 469 updates its forced A score fell from 88.83% to 6.42%. The independent readout sent all 896 A histories to the untouched second copy and retained 88.09% A. By the end of Discs it used the third copy for every A history. The aggregate score hides this loss in the first copy.

Three had already trained all copies on A. The second beat the first by just 0.41% on the initial D example. It took D, losing A from 87.08% to 6.30% while the first retained 88.97%.

| Policy | First A visit, episodes per copy 1 / 2 / 3 | D | Discs | A again | D again | Changes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Three | 425 / 32 / 23 | 0 / 192 / 0 | 0 / 0 / 480 | 240 / 0 / 0 | 0 / 240 / 0 | 66 |
| Quarter | 480 / 0 / 0 | 192 / 0 / 0 | 0 / 447 / 33 | 0 / 0 / 240 | 240 / 0 / 0 | 7 |
| Half | 480 / 0 / 0 | 192 / 0 / 0 | 0 / 480 / 0 | 0 / 0 / 240 | 240 / 0 / 0 | 3 |

At each change of visit the following table gives the selected copy and the best available reduction in prediction error relative to the previous writer. The previous writer could itself be best.

| New visit | Three | Quarter | Half |
| --- | ---: | ---: | ---: |
| D | 2, 0.41% | 1, 0% | 1, 0% |
| Discs | 3, 54.84% | 2, 75.91% | 2, 75.91% |
| A again | 1, 93.55% | 3, 88.39% | 3, 92.72% |
| D again | 2, 92.53% | 1, 92.66% | 1, 92.66% |

Quarter held the previous writer on 80 of 87 offers from other copies. Half held on 40 of 43. Their first difference came after 811 identical episodes. During Discs, copy 3 offered 39.32% lower error than copy 2. Quarter switched and Half stayed.

## Transfer test

We required 60% joint, 80% D and 45% food together at all 30 readings from 264k onward. All three policies passed from the first completed D episode at 240,500 ticks through all 34 readings after D appeared. Mean joint below uses the four visit ends at 336k, 576k, 696k and 816k. Differences are percentage points using unrounded scores. Near and Surprise are the earlier visual writers evaluated with the same suffix readout.

| Writer | Mean joint | vs Three | vs Near | vs Surprise | Required passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Three | 86.74% | — | +21.83 | +0.01 | 30/30 |
| Quarter | 86.22% | −0.52 | +21.31 | −0.51 | 30/30 |
| Half | 86.36% | −0.38 | +21.45 | −0.37 | 30/30 |
| Near | 64.91% | −21.83 | — | −21.82 | 22/30 |
| Surprise | 86.73% | −0.01 | +21.82 | — | 30/30 |

The separate minima from the first completed D episode were as follows.

| Writer | Joint | A | D | Food | Poison |
| --- | ---: | ---: | ---: | ---: | ---: |
| Three | 86.49% | 88.80% | 88.18% | 51.86% | 57.47% |
| Quarter | 85.89% | 86.80% | 88.21% | 54.25% | 61.43% |
| Half | 86.09% | 86.96% | 88.21% | 54.25% | 61.43% |

Half and Near trained the same copies for all 1,152 episodes through the end of Discs. When A returned, Half handed it to copy 3. Near sent it to the D copy. By the end of that visit joint was 86.30% for Half and 0.30% for Near. Near recovered to 86.47% in the first episode back on D. This is why the final test alone cannot measure retention.

## Checks and limits

The checker verified the input hashes against vm-00293, assignments, paired training prefixes, idle copies, optimizer clocks and losses. It independently replayed the first episode of each visit and recounted all 46 open readings per new arm. All 137 tests passed. The closed exam stayed sealed.

This is one known order with long visits. The readout compares three predictors on every history, and the initial copies already knew A and motion. Spare copies can retain those skills even if a writer loses them. The small differences among successful policies do not establish a ranking on fresh streams.

Use the project CPU and CUDA environments with the vm-00222, vm-00241 and vm-00293 archives.

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

A clean export of `exp/vm-00302` matched the source manifest and passed 137 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Test the same decision when no untouched copy knows the old rule. Continue measuring the original writer separately from retrieval across all copies.
