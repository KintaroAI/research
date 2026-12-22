# vm-00311 · Recognize the same rule at another speed

**Complete · 2026-12-22.** Source `exp/vm-00311` · [Plan](../tasks/00326-retime.md) · [Observations](../dev/retime_inputs.py) · [Routing](../dev/retime_run.py) · [Checks](../dev/retime_check.py) · [Makefile](Makefile)

**Presenting the last five images separated by visible changes at the original speed removed all 1,919 false alarms on familiar A at the new speeds.** The best combination still passed only 70 of 126 changed timing tests. Correctly recognizing a familiar transformation does not tell the router which familiar slot to use.

[Watch the two clocks and their effects on allocation](/home/user/data/research/visual-motor-agent/exp_00311/videos/route.mp4) · [All counts](/home/user/data/research/visual-motor-agent/exp_00311/summary.json)

![Timing, recognition and assignment in the four combinations](images/accuracy.png)

## Intervention

We used the [same 29 timing conditions](../00305-tempo/README.md). Each one had 112 boards per rule and 112 clips from one motion recording. The model already knew A and Discs. D was new. For every 38-frame observation the original frozen predictor made one forecast of eight frames from 24. The [error threshold](../00300-envelope/README.md) stayed at 0.0341093. We changed two decisions independently.

- **Last** used the actual last 32 frames. **Retime** took the last five runs of identical pictures, showing the pictures for 6, 7, 7, 7 and 5 frames. If there were fewer than five runs or an interior run lasted less than four ticks, we kept the original 32. We chose the schedule to match a familiar phase of the training clock.
- **One** committed the routing key of an unused slot immediately. **Two** required two successive requests after the initial slot opened. It still assigned the first example to the spare. If the second request never came, that provisional assignment counted and the routing statistics stayed untouched.

Every method used the **original** first 24 frames for visual similarity. Only the probe saw a changed clock. The decision at tick 38 used observed pixels only. We made no weight updates and measured no ability to forecast actual future timing.

## Which part worked?

All 3,248 observations of each letter rule qualified for retiming. None of the 112 motion observations did. The Last probe falsely marked A as unfamiliar once at the original speed, 560 times on six-tick displays, 751 times on eight-tick displays and 608 times under jitter. Retime made zero such errors. Both marked every D as unfamiliar and every motion clip as familiar. This passed the separate recognition criterion.

The blocks were D for 56, Discs for 112 and A for 112 observations, in all six orders, followed by 56 more D. Each pass started with three empty slots. We scored assignments using one fixed mapping of the three slots to the three worlds over the full pass. We required at least 99% correct for each world, at most two consecutive errors and at least 95% correct identification per world on the usual independent 24-frame open tests.

| Clock | Orders | Last One | Last Two | Retime One | Retime Two |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 48 | 28 | 44 | 28 | **48** |
| Six | 36 | 8 | 4 | 12 | **24** |
| Eight | 48 | 2 | 2 | 32 | **32** |
| Jitter | 42 | 0 | 0 | 14 | **14** |

| Total assignment mistakes | Last One | Last Two | Retime One | Retime Two |
| --- | ---: | ---: | ---: | ---: |
| Original, 16,128 decisions | 2,214 | 22 | 2,212 | 16 |
| Changed, 42,336 decisions | 10,455 | 11,129 | 7,133 | 2,419 |

At the changed speeds, waiting for confirmation with the original probe **cost** four passes and 674 extra errors. Waiting with the retimed probe **gained** 12 passes and removed 4,714 errors. Retiming with immediate admission gained 48 passes and removed 3,322 errors. With confirmation it gained 64 passes and removed 8,710 errors. At the original speed, confirmation gained 16 passes with Last and 20 with Retime. The combined rule passed the original tests and more than halved changed speed errors. It missed the planned minimum of 120 changed speed passes.

## Why the remaining 56 failed

- In 12 cases, all six orders at eight ticks and starting ages zero or seven, the combined rule assigned all 336 examples correctly but the final lookup failed. For example, after eight-tick displays starting at age zero with D, motion and A in that order, only 787 of 896 open A histories selected the A slot.
- In 22 cases it exceeded the per-world error budget without a long streak or a failed open lookup. A few scattered mistakes are enough. Confirmation left 170 assignments to abandoned spares across the changed conditions.
- In the other 22 it made longer runs of errors. At six ticks and starting age two, with A first and D next, it assigned the first three A boards to slots 1, 2 and 2 using the video numbering. Two consecutive requests can still consume a spare during one world.

## Checks and limits

All 87 tests passed. The audit reconstructs the pixel sequences and their timing, both sets of probe errors, the raw keys, all 696 paths, provisional assignments, open decisions and scores. Last One had to match the earlier assignments and open choices exactly. The closed exam stayed sealed.

These conditions reuse board orbits and orderings. The method assumes exact repeats and knowledge of the original cadence. It could fail immediately under sensor noise or a slow pan. The probe uses a completed observation. It gives no new information to the real-time open forecast.

Use the project CPU environment with the vm-00222, vm-00241, vm-00290, vm-00300 and vm-00305 archives.

```sh
export OUT="$(mktemp -d)"
make test run
```

An independent run from a clean source tree reproduced every result file, chart and video byte for byte. The plan, Makefile and complete development tree matched the subsequent export of `exp/vm-00311`. That export passed 87 tests and reproduced the media again.

## Next

Keep the two-request rule and retimed probe. Use the probe's existing 24-frame encoded input for the writer key as well. Leave open tests unchanged to check whether the resulting centers match ordinary visual histories.
