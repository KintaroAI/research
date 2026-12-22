# vm-00363 · Learning a seventh world by giving up one optimizer history

**Complete · 2026-12-22.** Source `exp/vm-00363` · [Plan](../tasks/00378-seventh.md) · [Stream](../dev/seventh_inputs.py) · [Router](../dev/seventh_route.py) · [Training](../dev/seventh_train.py) · [Scoring](../dev/seventh_eval.py) · [Audit](../dev/seventh_check.py) · [Video](../dev/seventh_media.py) · [Makefile](Makefile)

**The model learned a seventh world while preserving the six familiar worlds on the open tests.** Given the same boards, the existing full router scored 5.32% paired D+G accuracy. This requires both rules to give the correct answer on a cell where they disagree. Trading one saved AdamW history for a new specialist raised that score to **84.41% at 1,000 ticks and 88.24% at 6,000**. The older specialists retained every committed parameter. Only one optimizer history remains. The cost of returning to old worlds is still unknown.

[Watch the router and compare the actual forecasts](/home/user/data/research/visual-motor-agent/exp_00363/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00363/summary.json)

![New letter conflicts, familiar scores and matched forecasts with and without the trade](images/accuracy.png)

## What changed

We resumed [vm-00351](../00351-journey/README.md) at tick 52,596. Both arms carried over the last 31 real frames, the active F writer, optimizer, pending block, quarter learning rate, key sums and streak. We dropped 12 old padding frames and regenerated every prediction window at the join. Another 16 frames padded the new encoding batches and were excluded from routing, training and scoring. One shared Transformer supplied the frozen matrices. Each specialist replaced 15,808 values in that Transformer. The image encoder and decoder remained frozen.

Both arms saw the same 6,000 ticks of G, with 12 fresh boards from seed 378 and one letter transition every seven ticks. The first 31 completed windows also contain F. The learner had no schedule or world labels. It could update once per eligible completed 24-to-8 prediction. There was no training replay. We used open questions to read the old skills without training on them.

**Full** kept the existing four private vectors and two saved optimizer histories. It continued to predict when it refused to learn. **Trade** could spend one of those histories on a fifth vector and a sixth visual key. A and Discs already share the fixed reference. A refusal frees the provisional key sum for measuring agreement among 32 consecutive high-error refusals. To qualify, their mean signature must be at least as coherent as the nearest compatible key.

- Both policies tried 13 more updates to F as the first G frames arrived. The streak broke before confirmation. They discarded those 13 changes along with 38 provisional steps inherited from F.
- At tick 45 the first block fell short of D's agreement threshold, 0.9484 against 0.9785. At tick 77 the next block reached 0.9862. Trade copied D's committed values, seeded the new key and began learning G.
- D had no saved optimizer history. Trade released E's history, retained F's temporarily, and started G with fresh Adam moments at a quarter rate. When a second block of 32 updates confirmed the first at tick 140, G took the one remaining saved history. The reduced rate lasted through tick 512. Subsequent G activations used the full rate.

| Storage counted | Full | Trade after recruitment |
| --- | ---: | ---: |
| Private vectors | 4 | 5 |
| Saved AdamW histories | 2 | 1 |
| Visual keys plus two delayed sums | 5 + 2 | 6 + 2 |
| Bytes for those arrays | 620,544 | 573,696 |

Both fit the 634,624-byte budget. One saved pair of moments costs 126,464 bytes. A vector and key cost 79,616 together. The difference is **46,848 bytes**. The budget covers the persistent specialist arrays. For context, the following items fall outside that budget.

- The working copy and pending copy each hold 189,696 bytes of private values and moments before clocks. The shared matrices take 10,733,568 bytes and vision parameters take 5,656,592 bytes. A fixed reference also needs its own 63,232 bytes of private values.
- In the saved format the two key counters and mapping take 85 bytes before the trade and 102 after, ignoring archive padding. The saved optimizer clocks and resident indices take 32 then 16 bytes. The fixed private coordinate list takes 126,464 bytes.
- The recording holds 24,768,512 bytes of frames, 24,756,224 of cached encodings, 48,128 of reference losses and 220 of board metadata. These files allow deterministic reproduction. The learner never samples them for extra training.

These are array payloads. Python objects, scalar control state, execution buffers, gradients, audit records and file overhead make total runtime and disk usage larger.

## Learning the differences

D, F and G are deterministic rules for changing 16 letters. F swaps two adjacent letters in D's cycle. G swaps two others half a cycle away. Each swap changes three successors. All three questions end in the same 64 × 64 image but have different histories. We decode the seventh predicted frame. D+G requires both answers right on each of 2,688 disputed cells. F+G uses 5,376. The three-rule score requires all three answers right on the union. The G changed column is G alone on the D+G conflict set.

A shortcut would score well overall. On the G questions, **the unchanged D specialist scores 73.04% overall and 5.88% on the three changes**. Its paired D+G score is 0.37%. Full routed all 896 G questions to the frozen reference, giving 6.08% overall and 5.32% paired D+G at every reading. From tick 500 onward Trade routed every G question to the new specialist.

Percentages below use the actual visual router. The live model includes provisional learning. Kept scores use only confirmed weights.

| Tick | G | G changed | D+G | Kept D+G | F+G | Kept F+G | All three | Kept three |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 6.08 | 6.06 | 5.32 | 5.32 | 5.36 | 5.38 | 5.28 | 5.28 |
| 500 | 77.50 | 31.55 | 28.83 | 28.01 | 57.57 | 57.09 | 57.37 | 56.88 |
| 1,000 | 88.02 | 86.27 | 84.41 | 84.82 | 85.38 | 85.60 | 85.14 | 85.32 |
| 3,000 | 89.75 | 91.41 | 87.54 | 87.57 | 87.22 | 87.20 | 86.68 | 86.70 |
| 4,000 | 90.07 | 92.71 | 88.17 | 88.17 | 87.44 | 87.48 | 86.96 | 86.96 |
| 5,000 | 89.84 | 92.82 | 88.13 | 87.35 | 87.48 | 86.96 | 86.96 | 86.55 |
| 6,000 | 89.84 | 91.37 | 88.24 | 88.17 | 87.41 | 87.39 | 86.96 | 86.94 |

The live paired D+G gain over Full was 82.92 percentage points at the end, and the committed gain was 82.85. The first sampled D+G score above 60% came at tick 1,000. At tick 500 the 77.50% overall G score hid 31.55% accuracy on the changed cells. Both readouts passed all nine accuracy floors at every planned late reading from 3,000 through 6,000. Full failed the G, D+G and F+G floors.

## What survived

Neither arm changed an old key sum, an old committed vector or a familiar open routing choice. At every reading after the opening, both arms and both readouts agreed on the familiar scores.

| Familiar measure | Live at entry | Committed at entry | All later readings |
| --- | ---: | ---: | ---: |
| A+D | 86.22% | 86.22% | 86.22% |
| D+F on disputed cells | 86.09% | 86.24% | 86.24% |
| D | 89.24% | 89.24% | 89.24% |
| E | 89.42% | 89.42% | 89.42% |
| F | 89.49% | 89.52% | 89.52% |
| Discs food / poison | 55.91% / 61.62% | 55.91% / 61.62% | 55.91% / 61.62% |
| Breakout paddle | 81.64% | 81.64% | 81.64% |
| Breakout ball | 1/1,005 | 1/1,005 | 1/1,005 |

The small rise on D+F reflects rollback of the inherited live F changes. Breakout measures position eight ticks ahead within two pixels. Paddle reached 836/1,024. The poor ball result remains.

Full refused 5,987 windows and retained no new learning. Trade refused 172 and left another 355 without a writer while the streak grew. Of 5,460 G updates, 4,992 became permanent, 411 were discarded and 57 remained provisional. All 4,992 retained updates went to G. Its key gained 4,992 observations including the initial signature. No retained change to weights or keys crossed the F-to-G switch. **Within G**, 146 updates crossed a board reset. Only the 31 windows at ticks 5,001 through 5,031 became permanent. These windows contain one rule and two boards. The test passes for separation of worlds. A requirement to reject every board transition would fail.

## Checks and limits

Preflight checks caught the old idle index colliding with the new slot and a precision change when stacking the extra key. We corrected both before training and regenerated the decisions. The final trace uses slot 5 for the reference or idle state, slot 4 for G and float32 sums throughout. All 144 tests passed. The independent optimizer reconstruction matched all 13 Full and 5,473 Trade steps, including both components of the training loss. No open 24-frame history appeared in the continuation. A fresh run on the same GPU from the archived stream, routing, training and evaluation code reproduced every input, selection, training file, forecast and score byte for byte.

This is one seed, a close relative of a familiar rule and repeated open measurements. The closed exam stayed sealed. The result establishes acquisition while old worlds are absent over this interval. It leaves continued adaptation, genuinely different worlds and the next exhausted bank open. The remaining 60,928 bytes under budget after recruitment cannot hold another full vector and key.

From this directory with the project environments and archives vm-00222, vm-00241, vm-00290, vm-00300 and vm-00351, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

The check target independently replays the recorded optimizer steps for verification. These checks never feed the training process.

A clean export of `exp/vm-00363` matched the source manifest and passed 144 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Return to all seven worlds in one stream of unequal visits, without labels. Measure accuracy before and after each return, time to the first confirmed update, how often a cold start discards progress and whether G survives after its optimizer history is replaced.
