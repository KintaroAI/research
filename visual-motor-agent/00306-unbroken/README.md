# vm-00306 · No reset after the first observation

**Complete · 2026-12-22.** Source `exp/vm-00306` · [Plan](../tasks/00321-unbroken.md) · [Stream and forecasts](../dev/unbroken_inputs.py) · [Routing](../dev/unbroken_run.py) · [Audit](../dev/unbroken_check.py) · [Makefile](Makefile)

**Established visual contexts handled all 174 hidden changes in both orders. None of the three methods starting with empty slots passed.** A single forecast error separated A from D on more than 99.8% of their pure examples, but the third slot captured the transition to motion. It missed almost every subsequent Discs example.

[Watch the active slots through the switches](/home/user/data/research/visual-motor-agent/exp_00306/videos/route.mp4) · [Counts, delay of each switch and open scores](/home/user/data/research/visual-motor-agent/exp_00306/summary.json)

![Slot activity at the first motion cut and results across the full stream](images/accuracy.png)

## No episode boundary

Sixteen fresh boards each supplied 2,500 frames of continuous letter transformations. A shifts the letters, D substitutes them. Each display lasted seven ticks. Runs alternated between 48–80 and 8–16 actions. Every 2,500 letter frames we inserted 500 frames of a new passive Discs recording. The next letter stretch started on a fresh board. We also rotated the full stream by 3,000 frames so the other rule appeared first. These are two starting points on the same 48,000 frames.

All methods chose a writer for each complete example ending at ticks 38 through 48,000. The first 24 of 32 frames supplied the key. An error mark, where used, came from predicting the following eight with frozen vm-00241 and applying the [recent maximum](../00300-envelope/README.md). That observed outcome may inform an update. It cannot select the forecast it scores. There were 42,569 pure and 5,394 mixed examples per order. No choices were skipped or reset and no model weights changed.

- [Radius](../00298-radius/README.md) used three mature centers, mean distances and a 0.05 preference for the previous choice.
- Visual, Last and Seven started with empty slots. They kept the running key sums and counts, with the [same recruitment rule](../00299-familiarity/README.md) applied at every eligible tick. Visual supplied a constant familiar mark. Last used the latest prediction error. Seven used a strict majority of the latest seven marks, all available by the update tick.

## Where the examples went

For scoring, one permutation for the full order maximized correct assignments on pure examples. Radius kept its established mapping. A mistake streak ends on a correct or mixed example. A recovery starts with eight consecutive correct decisions before the next change. We measured delay at the update tick, eight frames later than the decision timestamp in [vm-00298](../00298-radius/README.md).

| Start | Method | Wrong pure A | Wrong D | Correct motion of 7,504 | Longest mistake run | Changes | Recovered by 31 of 174 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | Radius | 0 | 0 | 7,504 | 0 | 193 | 174 |
| A | Visual | 0 | 17,453 | 7,504 | 515 | 62 | 102 |
| A | Last | 29 | 0 | 5 | 469 | 294 | 174 |
| A | Seven | 9 | 0 | 0 | 469 | 241 | 169 |
| D | Radius | 0 | 0 | 7,504 | 0 | 192 | 174 |
| D | Visual | 0 | 17,447 | 7,504 | 515 | 62 | 102 |
| D | Last | 29 | 0 | 4 | 469 | 293 | 174 |
| D | Seven | 9 | 0 | 0 | 469 | 237 | 169 |

Visual used one slot for both letter rules. The global mapping credited it for A, the slightly more frequent pure rule. It spent the other two slots at the transition to motion. Both error-based methods separated the two letter rules and failed on motion. Seven regained the remaining five switches by 100 frames in each order. All five were exits from motion, with delays of 32 or 33 frames. The other counts did not change at 100.

**Eight consecutive correct decisions can be misleading.** Last and Seven appeared to recover on every one of the 16 motion entries in each order after 11–13 ticks. Each eight-hit run finished while the example still mixed two worlds. On the first entry with A first, motion began at tick 2,501. Seven opened its last slot at 2,512 and Last at 2,513, both with an unfamiliar mark. Last returned to the A slot at tick 2,524 and Seven at 2,527. At 2,532 the first pure Discs example went to the A slot in both cases. Every selection of the third slot in both orders carried an unfamiliar mark. The A slot became the only eligible destination for familiar examples. Last sent 7,499 of 7,504 pure motion examples to A in each order, and Seven sent all 7,504.

| Start | Median delay into stable runs | Into rapid runs | Into motion |
| --- | ---: | ---: | ---: |
| Radius, A first | 23 | 13 | 27 |
| Radius, D first | 21.5 | 13 | 27 |
| Last, either | 4 | 4 | 13 |
| Seven, either | 7 | 7 | 13 |

Each order had 82 changes into stable runs, 76 into rapid runs and 16 into motion. In the A-first order, of the 5,394 mixed examples, Radius assigned 1,400 to D, 244 to motion and 3,750 to A. Last assigned 2,731, 534 and 2,129. Seven assigned 2,738, 518 and 2,138. The complete destination tables cover both orders.

## Independent open lookup

For each open history the closest occupied center by cosine wins, using only the 24 visible frames. Radius identified 891/896 A, 896/896 D and 1,024/1,024 Discs in both orders. Last and Seven identified 821 A and all D. Last identified 62 motion histories with A first and 84 with D first. Seven identified zero in either order.

Only Radius met all four floors in both orders. Each world needs 99% pure routing and 95% open identification. The longest mistake streak may be eight. At least 95% of changes must recover by 31 ticks. Correct routing alone cannot show whether updates through transitions preserve the skills.

## Checks and limits

An independent audit regenerated the 48,000 frames, clips and forecast errors and checked all decisions, counts and readings. All 71 tests passed. The circular cache permits two different starts from one set of arrays. Only windows fully within each order are eligible and the first vote is taken from the order's own first 32 observations. The two starts share all board orbits and one Discs seed. The closed exam stayed sealed.

With the project CPU environment and archives of vm-00222, vm-00241, vm-00290, vm-00291 and vm-00300, run the following.

```sh
export OUT="$(mktemp -d)"
make test run
```

An independent run from a clean source tree reproduced every result file, chart and video byte for byte. The plan, Makefile and complete development tree matched the subsequent export of `exp/vm-00306`. That export passed 71 tests and reproduced the media again.

## Next

Require continued requests before committing an unused slot. Track whether a rapid recovery survives into pure windows, especially on entering motion.
