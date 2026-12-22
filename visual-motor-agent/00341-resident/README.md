# vm-00341 · Four specialists take turns with two optimizer histories

**Complete · 2026-12-22.** Source `exp/vm-00341` · [Plan](../tasks/00356-resident.md) · [World order](../dev/resident_inputs.py) · [Routing](../dev/resident_route.py) · [Update policy](../dev/resident_train.py) · [Scoring](../dev/resident_eval.py) · [Verification](../dev/resident_check.py) · [Makefile](Makefile)

**All four private predictors could learn again.** Each kept 7,040 correct new updates. No update from a mixed or wrongly assigned window became permanent. On the open test, the live paddle score dipped to 68.07% at 32k, below the required 70%. Committed weights scored 73.14% then. Neither policy passed both the access and live performance tests.

[Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00341/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00341/summary.json)

![Six-world switches, optimizer replacement and accuracy](images/accuracy.png)

## What it costs to let a specialist come back

We resumed [vm-00340](../00340-repack/README.md) after F, including the working copy, pending block, optimizer states, proposal history and last 31 frames. There are four private vectors of 15,808 values each on one shared Transformer. Two have AdamW histories. One fixed reference predicts A and Discs. Vision and the shared matrices stayed frozen.

For both arms the 48k stream contained 60 visits of 800 ticks each. Every directed change between the six worlds occurred twice, including the first change from F. The schedule used seed 356. Boards and motion traces were fresh. The router saw observation histories and the fixed reference's error as targets arrived. No world or boundary labels, replay or synthetic examples drove the updates. The same keys were writable in both arms, D and F.

- **Parked** retained D and F as the only writable specialists.
- **Replace** started any specialist missing its history from its own stored values with zero moments and step zero. It kept the same learning rate of 0.0003. The least recently committed history lost its place only when a new writer confirmed a block. The corresponding predictor kept its weights.

The budget still includes 587,776 bytes for private values, moments and key sums, with the same working and pending buffers in both arms. Ordering the two resident indices tracks recency. We allowed the first write on the 32nd consecutive proposal. The first block entered permanent storage on the 64th successive update.

## Who actually got to learn?

| Policy | Breakout | D | E | F | Mixed updates | Mixed retained | Cold starts | Histories replaced |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parked | 0 | 7,040 | 0 | 7,040 | 221 | 0 | 0 | 0 |
| Replace | 7,040 | 7,040 | 7,040 | 7,040 | 459 | 0 | 28 | 28 |

The four world columns count correct, permanently retained updates from this recording. Both arms also confirmed 32 pending F updates from the earlier recording and discarded 26 more. None of the 28 cold starts stalled before confirmation. Interruption tests cover that case separately. The 31 transition windows per switch are mixed because a complete training sample spans 32 frames. An accepted proposal can still enter a key immediately, even if a weight update later rolls back.

## Scores

D+F requires both predictions to be correct on the 2,688 matched letter conflicts. The committed columns use the same visual reader with temporary weights removed. All scores are percentages except the last column, which gives live ball hits out of 1,005. Parked scored 75.59% on the paddle throughout and zero on the ball.

| Tick | Parked D+F | Replace D+F | Replace A+D | Replace E | Replace paddle | Committed paddle | Ball hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 85.42 | 85.42 | 86.19 | 89.29 | 75.59 | 75.59 | 0 |
| 500 | 85.38 | 85.38 | 86.19 | 88.79 | 75.59 | 75.59 | 0 |
| 3,000 | 85.57 | 85.57 | 86.24 | 89.59 | 75.59 | 75.59 | 0 |
| 6,000 | 85.57 | 85.57 | 86.24 | 88.76 | 78.52 | 78.52 | 0 |
| 12,000 | 85.57 | 85.57 | 86.24 | 89.10 | 77.05 | 77.05 | 0 |
| 24,000 | 85.79 | 85.79 | 86.27 | 89.25 | 79.10 | 79.10 | 2 |
| 28,000 | 85.64 | 85.68 | 86.36 | 88.73 | 79.10 | 79.10 | 2 |
| 32,000 | 85.71 | 85.75 | 86.36 | 88.74 | 68.07 | 73.14 | 2 |
| 36,000 | 85.86 | 85.86 | 86.31 | 88.13 | 73.14 | 73.14 | 2 |
| 40,000 | 85.83 | 85.83 | 86.47 | 88.49 | 79.98 | 78.12 | 0 |
| 44,000 | 85.68 | 85.71 | 86.33 | 89.29 | 79.79 | 79.79 | 1 |
| 48,000 | 85.83 | 85.83 | 86.28 | 89.29 | 71.48 | 71.48 | 1 |

Across the seven late readings, Replace averaged 75.81% on paddle, versus 75.59% for Parked. E averaged 88.85% versus 89.29%. Paired D+F averaged 85.78% versus 85.76%. Update access alone produced no clear general advantage. The largest visible cost was instability on the paddle, which lost 52 hits at tick 32k relative to committed weights. Both policies cleared every late floor with committed weights. Only Parked cleared every live floor and it failed the access test. In Replace, live D stayed at least 89.37%, food stayed at 55.91% and poison at 61.62%. Neither learned reliable ball prediction.

## Verification and limits

The verifier reconstructed the schedule and inputs, found no repeated open histories, traced ownership and promotions, replayed 1,000 ticks from each arm, checked checkpoints and recounted decisions and forecasts. For each arm, the first 6k ticks of the long run reproduced its screen, including committed scores. All 368 tests passed. This is one balanced return stream with regular visits and a previously trained bank. It tests the ability to resume learning. A harder test would change the skill during absence. The closed exam stayed sealed.

From this directory with the project environments and archives vm-00222, vm-00241, vm-00290, vm-00300, vm-00318 and vm-00340, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

Use END=6000 in a separate output directory to reproduce the gate. The default is 48k.

A clean export of `exp/vm-00341` matched the source manifest and passed 368 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Check how much of the early acquisition speed came from transferring the parent values or its optimizer state. Also test delaying routing memory changes and reducing the size of cold updates.
