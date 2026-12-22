# vm-00307 · How long should the last slot wait?

**Complete · 2026-12-22.** Source `exp/vm-00307` · [Plan](../tasks/00322-patience.md) · [Decisions](../dev/patience_run.py) · [Checks](../dev/patience_check.py) · [Makefile](Makefile)

**No fixed delay we tested passed in both orders.** After 16 consecutive requests, the first use of the last slot lasted one tick with A first and 473 with D first. Waiting for 32 requests preserved a useful motion slot both times. The price was a run of 12 wrong assignments at the first motion visit.

[Watch how the third slot opens](/home/user/data/research/visual-motor-agent/exp_00307/videos/route.mp4) · [All counts](/home/user/data/research/visual-motor-agent/exp_00307/summary.json)

![Commitment and motion routing at four waiting times](images/accuracy.png)

## One new counter

[vm-00306](../00306-unbroken/README.md) opened the last slot during the transition from letters to motion. Use the same observations from both starting points. Each 48k stream contains 47,963 opportunities to assign a completed example to a writer. The last eight observed frames provide the target for a single prediction error, as in Last. The model and vision stay frozen. We update the routing statistics only.

Use the first slot immediately. Count consecutive requests for another slot, even across changes in the familiarity mark. During the wait, add the example to the most similar eligible existing slot, with the usual 0.05 preference for the previous writer. If no slot matches the mark, compare all occupied slots. On admission, add only the current example to the new slot. A selection that requests no spare resets the counter. Every run had two uninterrupted requests long enough to recruit both additional slots. The four delays deferred 0, 14, 30 and 62 decisions respectively.

## Results

The first motion frame is 2,501. The first complete motion window ends at tick 2,532. A one-to-one mapping from slots to worlds is fixed for scoring each run, using pure windows only.

| Start | Required | First use of slots 2 / 3 | Pure motion hits of 7,504 | Longest pure mistake | Recovered by 31 of 174 | Open motion of 1,024 |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| A | 1 | 533 / 2,513 | 5 | 469 | 174 | 62 |
| A | 8 | 540 / 2,519 | 5 | 469 | 173 | 133 |
| A | 16 | 548 / 2,527 | 0 | 469 | 158 | 0 |
| A | 32 | 564 / 2,544 | 7,487 | 12 | 172 | 1,024 |
| D | 1 | 411 / 2,513 | 4 | 469 | 174 | 84 |
| D | 8 | 418 / 2,520 | 4 | 469 | 173 | 134 |
| D | 16 | 426 / 2,528 | 7,499 | 1 | 174 | 1,024 |
| D | 32 | 442 / 2,544 | 7,487 | 12 | 172 | 1,024 |

The pass requires 99% per world on pure assignments, no more than eight consecutive pure errors, 95% recovery by 31 ticks and at least 95% open identification per world. **Only 16 with D first passed.** It assigned 17,589 of 17,618 pure A windows correctly. All 17,447 D windows were correct. The 24-frame open lookup identified 891/896 A and 896/896 D. With A first the corresponding open counts were 821 and 896. The D slot had an unfamiliar majority and A had a familiar majority in every run. The third slot had an unfamiliar majority at 1 and 8 and a familiar majority at 16 and 32.

The two orders used different opening boards and different portions of the Discs recording. They also accumulated different centers. The one-tick difference in activation at 16 is a warning about sensitivity. We cannot infer that one tick alone caused the outcome. With A first, the slot received just 61 of 47,963 assignments, all mixed. With D first it received 7,623.

At 32, the streak of 12 misses was entirely due to holding the request at ticks 2,532–2,543. Both runs passed every other threshold, including 891/896 A and perfect D and motion open lookup. Neither short delay solved motion. At one request the first eight-correct run on each motion entry occurred while the windows were still mixed. At eight requests this happened on 15/16 entries in each order. Neither delay ever sustained even two consecutive correct pure motion assignments. Every delay, including on the short turns, sustained eight correct pure letter assignments after each of the 158 changes into a letter run per order.

## Checks and limits

An independent replay checked the inputs, each request, deferred choice, mark count, delay and score. One matched Last exactly in both orders. The tests passed after correcting a fixture whose initial slot absorbed the second example while waiting, then correcting the fixture's expected index for the first request. All 66 tests passed. No production decision changed. The closed exam stayed sealed. The orders reuse the same sequence and only change its starting point. There is no direct evidence of retention from gradient updates in this test.

With the project CPU environment and the vm-00290, vm-00300 and vm-00306 archives, run the following.

```sh
export OUT="$(mktemp -d)"
make test run
```

An independent run from a clean source tree reproduced every result file, chart and video byte for byte. The plan, Makefile and complete development tree matched the subsequent export of `exp/vm-00307`. That export passed 66 tests and reproduced the media again.

## Next

Let the spare become active immediately and wait before storing its routing statistics. Compare to a 24-request delay, a midpoint between 16 and 32 that matches the length of the visual history.
