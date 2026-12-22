# vm-00309 · Start from any of the three worlds

**Complete · 2026-12-22.** Source `exp/vm-00309` · [Plan](../tasks/00324-entry.md) · [Fresh data](../dev/entry_inputs.py) · [Routing](../dev/entry_run.py) · [Audit](../dev/entry_check.py) · [Makefile](Makefile)

**Both delayed commitment methods passed from A, D and Discs on a fresh 48,000-frame stream.** Activating a slot immediately and waiting for 32 requests before storing its routing key made seven mistakes among 42,693 pure examples in each order. The immediate commitment control sent almost every pure Discs example to the wrong slot.

[Watch the regular and interrupted sequences](/home/user/data/research/visual-motor-agent/exp_00309/videos/route.mp4) · [Assignment counts and scores](/home/user/data/research/visual-motor-agent/exp_00309/summary.json)

![Three starting worlds and the effect of a one-action interruption](images/accuracy.png)

## What transferred

We kept the [previous policies](../00308-probation/README.md) fixed. Seed 324 supplied 16 new board orbits, new starting ages and switch times, and a new passive motion recording. As in [vm-00306](../00306-unbroken/README.md), each 2,500-frame sequence of letter transformations was followed by 500 frames of Discs. A shifts a board, D substitutes the letters. The two rules alternated in stable runs of 48–80 actions and rapid runs of 8–16. Each action lasted seven ticks. We started each pass with three empty slots. In addition to the original order, we rotated by 3,000 frames to start on D or by 2,500 to start on motion. No supplied boundary, label or reset followed the first observation.

Each tick from 38 onward proposed a writer for the latest complete example of 24 inputs and eight observed targets. The visual key came only from the 24 inputs. The first slot always opened immediately at tick 38. An error above the original predictor's [recent maximum](../00300-envelope/README.md) gave the example an unfamiliar mark. The three methods differed in how they handled requests for another slot.

- **One** activated it and stored its first routing observation immediately.
- **Wait24** kept using the best eligible existing slot and adding to its statistics until the 24th consecutive request.
- **Provisional** used the new slot immediately, while holding all routing statistics fixed until the 32nd consecutive request. An interrupted request leaves the slot free for later use.

No Transformer weights changed. A slot selected as a provisional writer would receive updates during actual learning.

## Results on regular starts

The evaluation fixes a single slot-to-world mapping from all pure decisions per pass. Mixed examples cross at least one change. A mixed disagreement compares the chosen slot with the world at the **end** of the example. This need not be the ideal destination for learning.

| Start | Policy | Pure errors of 42,693 | Longest run | Mixed disagreements of 5,270 | Recovered by 31 of 170 | False recoveries |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A | One | 7,497 | 469 | 1,100 | 167 | 9 |
| A | Wait24 | 11 | 4 | 929 | 169 | 0 |
| A | Provisional | 7 | 2 | 887 | 170 | 0 |
| D | One | 7,497 | 469 | 1,103 | 167 | 9 |
| D | Wait24 | 11 | 4 | 956 | 169 | 0 |
| D | Provisional | 7 | 2 | 914 | 170 | 0 |
| Discs | One | 7,491 | 469 | 1,109 | 164 | 5 |
| Discs | Wait24 | 7 | 2 | 950 | 170 | 0 |
| Discs | Provisional | 7 | 2 | 904 | 170 | 0 |

The same seven pure Discs windows went to D in all three orders and the stress test. Each carried an unfamiliar mark. This is one set of seven mistakes seen from different starts. It routed every pure letter example correctly. Wait24 missed four additional pure motion examples in each letter start. Both identified 893/896 A, 896/896 D and 1,024/1,024 Discs at the final independent visual lookup using just 24 visible frames.

The floors were 99% pure routing and 95% final open identification in each world, at most eight consecutive pure mistakes and at least 95% of changes starting an eight-correct run by 31 ticks. Both successful methods reached all 170 by 100 ticks. A recovery counted as false if the early run was followed by a visit with pure examples but no correct pure assignment. Any such visit failed the test. One failed all three starts, even with 1,022/1,024 open motion identifications when starting from Discs. That lookup ignores the mark that constrains writers.

## A short interruption

We changed the 21st action in the first stable A run to D. The interruption lasted seven ticks, 142–148. Its substituted board was used for the next A action. Every frame from 142 through 2,500 differed from the original, so the two sequences differ beyond those seven ticks.

Provisional sent ticks 143–152 to slot two, six ending on D and four back on A. That ten-request run ended without commitment. It used the same slot again at tick 556, committing at 587. This is the first example here of provisional assignments whose neural updates, if applied, would survive an abandoned request. It leaves open whether those updates would help or interfere with later use.

Wait24 and Provisional both passed the interruption test. Provisional missed seven of 42,655 pure examples and recovered by 31 ticks on 171/172 changes. Wait24 missed 11 and recovered by 31 on 170/172. Neither had a false recovery. The seven-frame D visit cannot supply eight consecutive correct choices. One missed 7,497 pure examples and had nine false recoveries.

## Checks and limits

The independent audit rebuilt the new stream, the altered first sequence, clip encodings, observed forecast errors and every decision. It checked the common prefix, every final visual assignment and all scores. All 113 tests passed. The closed exam stayed sealed. Use the project CPU environment with the vm-00222, vm-00241, vm-00290 and vm-00300 archives.

```sh
export OUT="$(mktemp -d)"
make test run
```

The three starts share one recording and the stress run overlaps it. The model already knew A and motion. The letter timing stayed at seven frames. These results establish allocation on this sample, with no evidence yet about the skills produced by the proposed updates.

An independent run from a clean source tree reproduced every result file, chart and video byte for byte. The plan, Makefile and complete development tree matched the subsequent export of `exp/vm-00309`. That export passed 113 tests and reproduced the media again.

## Next

Train through all 47,963 proposed updates in the A-first order, retaining even the provisional updates. Use one packed Transformer initialized from vm-00241. Compare both successful policies and immediate admission, including cases where good routing and skill retention disagree.
