# vm-00321 · A spare slot for Breakout

**Complete · 2026-12-22.** Source `exp/vm-00321` · [Plan](../tasks/00336-vacant.md) · [Router](../dev/vacant_route.py) · [Learner](../dev/vacant_train.py) · [Evaluation](../dev/veto_eval.py) · [Verification](../dev/vacant_check.py) · [Makefile](Makefile)

**A spare slot kept D at 88.05% and learned the paddle. Ball prediction still failed.** At 48k ticks the model hit 751 of 1,024 paddles (73.34%) and none of 1,005 balls. Refusing without a spare had preserved D but hit only 19 paddles.

[Compare the three policies on the same frames](/home/user/data/research/visual-motor-agent/exp_00321/videos/forecast.mp4) · [Scores](/home/user/data/research/visual-motor-agent/exp_00321/summary.json)

![What the spare learned compared with refusal and forced assignment](images/accuracy.png)

## One more private vector

We repeated [vm-00320](../00320-veto/README.md) with one free slot. It holds 15,808 values, about 0.59% of one 2,699,200-parameter Transformer, plus two AdamW moments per value, one clock and routing state. The new slot inherited the base values and optimizer from vm-00241 at 960k. The other three resumed from vm-00317 Steady after 240k. The shared matrices and vision remained frozen. This increases capacity by one private slot and keeps a single Transformer for each prediction.

The writer requests the spare when no occupied slot of the right familiarity reaches 0.5 cosine similarity. To keep transition frames out of the new signature, it stores only the current key after 32 successive requests. Interruptions reset the count. Once full it can still refuse. The visual reader always predicts with the closest committed center. Training uses one completed example of 24 past frames and eight targets at rate 0.00030 on eligible ticks. The recording and frozen errors match vm-00319 seed 334 exactly. No boundary signal, experience replay or task labels entered learning.

## Recruitment

Tick 1 still updated Discs on a mixed example. Ticks 2–33 requested the spare. Its first key and first update occurred on tick 33. The spare received all 47,968 updates from there through 48k. D received none. All three original slots matched the refusal run at every saved checkpoint, including both moments and their clocks.

All 1,024 Breakout histories selected Discs at the opening. At every reading from tick 500 they selected the spare. All 896 D histories still chose slot 2. Visual A remained at 86.96%, joint A+D at 84.75% and D at 88.05%. Food went from 60.84% to 60.94% and poison from 66.06% to 66.02%. Forced D also stayed at 88.05%. All seven readings from 24k through 48k met the 60% joint, 80% D, 45% food and two-point D retention criteria.

## What the model learned

Each paddle and ball hit requires localization within two pixels at +8. Copying the last frame hit 273 paddles and six balls. The sustained paddle requirement was 70% at every late reading. The minimum was 70.90% at 44k. The required ball gain of two points over both opening and copying failed at every reading. The detector found no ball on 975 of 1,005 eligible forecasts at 48k.

| Ticks | Paddle hits | Paddle % | Ball hits | D % |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 19 | 1.86 | 0 | 88.05 |
| 500 | 362 | 35.35 | 0 | 88.05 |
| 3,000 | 772 | 75.39 | 0 | 88.05 |
| 6,000 | 728 | 71.09 | 0 | 88.05 |
| 12,000 | 810 | 79.10 | 0 | 88.05 |
| 24,000 | 746 | 72.85 | 0 | 88.05 |
| 28,000 | 766 | 74.80 | 0 | 88.05 |
| 32,000 | 740 | 72.27 | 1 | 88.05 |
| 36,000 | 820 | 80.08 | 0 | 88.05 |
| 40,000 | 810 | 79.10 | 0 | 88.05 |
| 44,000 | 726 | 70.90 | 1 | 88.05 |
| 48,000 | 751 | 73.34 | 0 | 88.05 |

## Limits and verification

The result shows partial acquisition on a visually distinct world with spare capacity. It does not solve reuse when full or demonstrate accurate small-object motion. We did not separate vision loss, sparse supervision and forecasting error here. This is one recording and one starting bank. The closed exam stayed sealed.

All 124 tests passed. Independent checks reconstructed selection, recruitment and all clocks, repeated the first 1,000 training ticks, sampled predictions on CPU and checked the open scores. To reproduce from this directory with the project environments and vm-00222, vm-00241, vm-00290, vm-00300, vm-00309, vm-00317, vm-00319 and vm-00320 archives, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

A clean export of `exp/vm-00321` matched the source manifest and passed 124 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Return to the three-slot bank and the visually similar letter rules D and E. Test whether protecting important coordinates lets the same private vector retain D while acquiring E.
