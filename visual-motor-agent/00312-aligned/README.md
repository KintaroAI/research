# vm-00312 · Remember the view that the model recognized

**Complete · 2026-12-22.** Source `exp/vm-00312` · [Plan](../tasks/00327-aligned.md) · [Inputs](../dev/aligned_inputs.py) · [Routing](../dev/aligned_run.py) · [Checks](../dev/aligned_check.py) · [Makefile](Makefile)

**Using the same visual timing for recognition and for storing the routing key raised passes at changed speeds from 70 to 126 out of 126.** This happened both on the development boards and on a new set. The new set had zero assignment errors. The development set still had isolated mistakes, including more at the original speed. This test changed no Transformer weights.

[Watch the writer and an open lookup](/home/user/data/research/visual-motor-agent/exp_00312/videos/route.mp4) · [All counts by timing and order](/home/user/data/research/visual-motor-agent/exp_00312/summary.json)

![Assignment and open identification at the original speed, two new speeds and jitter](images/accuracy.png)

## One change

Both versions took the last five runs of identical pictures observed in 38 frames and showed them to the frozen vm-00241 predictor for 6, 7, 7, 7 and 5 ticks. The model predicted the last eight of these 32 frames from the first 24. It saw a familiar example when the sum of pixel and latent mean squared errors was at most 0.0341093. This marked every A and Discs observation as familiar and every D observation as new on both sets.

**Raw** used the actual first 24 frames of the 38 to form the key that selects and updates a visual center, as in [Retime Two](../00311-retime/README.md). **Aligned** used the 24 frames already encoded for the prediction. When fewer than five runs were present or an inner run lasted less than four ticks, both used the original visual key and scored the actual final 32 frames. This fallback applied to every motion clip. The final independent open lookups still saw only 24 ordinary frames.

The first slot opened immediately. A spare became active on the first request, but its key was recorded only on a second consecutive request. Every assignment counted, including provisional ones. No world identity entered the selection.

## Evaluation

Each set used 112 boards per letter rule and 112 clips from one Discs recording. The fresh set used seed 327. It reused the same 29 schedules, including starting ages and seven jitter schedules. Each was evaluated in six block orders, all with a D return. These repetitions are dependent. One permutation matched slots to worlds across an entire order. A pass required at least 99% correct assignments in each world, no streak longer than two and at least 95% correct open identifications in each world.

| Clock | Orders per set | Develop Raw | Develop Aligned | Fresh Raw | Fresh Aligned |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 48 | 48 | 48 | 48 | 48 |
| Six | 36 | 24 | 36 | 24 | 36 |
| Eight | 48 | 32 | 48 | 32 | 48 |
| Jitter | 42 | 14 | 42 | 14 | 42 |

Both sets met the planned 48 original and 120 changed passes with at least a halving of changed speed errors. Counts below split wrong assignments by world. Each row covers 16,128 original or 42,336 changed decisions. A change in slot numbering can change many writer indices without changing accuracy, so we give both the raw differences and the scored errors.

| Set and timing | Different slot indices | Raw errors A / D / Discs | Aligned errors A / D / Discs | Longest streak Raw / Aligned |
| --- | ---: | ---: | ---: | ---: |
| Develop original | 16 | 16 / 0 / 0 | 32 / 0 / 0 | 1 / 1 |
| Develop changed | 3,407 | 2,077 / 6 / 336 | 84 / 0 / 0 | 112 / 1 |
| Fresh original | 2 | 2 / 0 / 0 | 0 / 0 / 0 | 1 / 0 |
| Fresh changed | 2,800 | 1,754 / 336 / 0 | 0 / 0 / 0 | 108 / 0 |

The development set's 116 Aligned mistakes were provisional assignments to a spare on A. These came from two A boards repeated under all 29 schedules. They could still send updates to an unintended slot during actual learning. The original clock cost 16 more errors there despite passing all conditions.

## Transfer to open lookup

With Raw, 12 orders per set had perfect assignments and still failed the independent lookup. These were eight-tick displays at ages zero and seven. At age zero in order D, Discs, A, D, the development A lookup rose from 787/896 to 892/896. On fresh boards it rose from 807/896 to 892/896. Neither set changed a single assignment in this example.

Across all conditions the per-world minima for Raw were 0/896 A, 896/896 D, 0/1,024 motion on development and 0/896 A, 0/896 D, 1,024/1,024 motion on fresh data. For Aligned they were 891/896 A on development and 892/896 on fresh data, with 896/896 D and 1,024/1,024 motion in both. There were no remaining cases of perfect assignments with failed lookup.

## Checks and limits

The independent audit reconstructs both sets of boards and clips, both views of the input, forecast errors, all writer choices and lookup outcomes. The development control had to reproduce vm-00311 exactly. All 100 tests passed. The closed exam stayed sealed.

Each observation came from a single world. These were assignment and lookup scores. They cannot establish retained forecasting ability, true timing prediction, or robustness to frame noise. The method relies on exact repeats and an available reference cadence. A second content set tests the same clock schedules.

Use the project CPU environment with vm-00222, vm-00241, vm-00290, vm-00300, vm-00305 and vm-00311.

```sh
export OUT="$(mktemp -d)"
make test run
```

An independent run from a clean source tree reproduced every result file, chart and video byte for byte. The plan, Makefile and complete development tree matched the subsequent export of `exp/vm-00312`. That export passed 100 tests and reproduced the media again.

## Next

Vary the clock inside a continuous stream that also changes rules. Measure which writer is active throughout transitions. Keep both the standard clock and the original lookup for comparison.
