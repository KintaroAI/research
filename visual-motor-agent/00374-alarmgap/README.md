# vm-00374 · A smaller switching margin spared the D model but cost the original A specialist

**Complete · 2026-12-22.** Source `exp/vm-00374` · [Plan](../tasks/00389-alarmgap.md) · [Training and alarm](../dev/alarmgap.py) · [Schedule](../dev/fivegap.py) · [Scoring](../dev/five_eval.py) · [Audit](../dev/five_check.py) · [Movie](../dev/five_media.py) · [Makefile](Makefile)

After 240,000 motion ticks, the original D model still scored 88.32% under the 10% rule. Under the 25% rule it scored 2.83%. The 10% rule passed every group requirement by using a different model for A. Neither policy kept both original letter specialists intact.

[Watch the full sequence of assignments and forecasts](/home/user/data/research/visual-motor-agent/exp_00374/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00374/summary.json)

![Both margins across 624 episodes and the scores of each Transformer](images/accuracy.png)

## Protect A and then keep D

Repeat the long absence in [vm-00370](../00370-fivegap/README.md) with the alarm from [vm-00369](../00369-threeskills/README.md). Both start with 24k ticks of A, 24k of D, 240k of moving Discs, then 12k each of A and D. We require the first A writer to keep at least 80% A from 24k through 288k. A different model trained on D must reach 80% by 48k and hold it through 300k. Both also need to pass the ordinary open scores.

Each policy started with five independent 2,699,200-parameter Transformers, all copied from the same vm-00241 checkpoint at 960,000 ticks. Each inherited 900,480 AdamW updates, including moments. The predictors knew A and moving Discs. They had never trained on D. Vision from vm-00222 stayed frozen. Together the five sets of weights and moments take about 162 MB in float32 before vision and working memory.

Each 500-tick episode has a known start. The router receives neither the world ID nor the visit boundaries. Each predictor uses the first 16 frames to forecast the next eight. At frame 24 we can measure the sum of latent and pixel mean squared errors. Quarter proposes a switch only when the best challenger reduces the incumbent's error by over 25%. Ten uses over 10%. When seeking the best candidate, ties go to the lowest index. The margin rule still favors the incumbent. Only the selected Transformer learns, once per completed 24-to-8 window, 469 updates per episode at learning rate 0.00003. There is no training replay. Both policies see the same seed-1 episodes on an RTX 3090.

For each separate open test history, both policies select the minimum-error predictor afresh using the observed suffix. This evaluates access with 24 frames of context. The training writer can differ. No future target enters that choice. The test then asks for eight new frames. A shifts letters and D substitutes letters on boards with the same final view. Each letter score counts 14,336 cells at +7. Joint requires both forecasts correct on the 13,349 cells where the answers differ. Food and poison count 2,048 objects each within two pixels at +8. All scores below are percentages. Informed joint uses the best individual model for each letter rule selected with the test answers, for diagnosis only.

An alarm can override the proposal. If the proposed model has taken at least 32 episodes and the observed error exceeds three times its own prior mean, use the lowest-error experienced alternative still within its range. If none qualifies, use a model with zero assignments if one remains. Only assigned episodes enter a model's history.

## Where the paths diverged

| Policy | Visit | T1 | T2 | T3 | T4 | T5 | Within-visit switches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Quarter | A to 24,000 | 48 | 0 | 0 | 0 | 0 | 0 |
|  | D to 48,000 | 0 | 48 | 0 | 0 | 0 | 0 |
|  | Discs to 288,000 | 0 | 479 | 1 | 0 | 0 | 2 |
|  | A to 300,000 | 24 | 0 | 0 | 0 | 0 | 0 |
|  | D to 312,000 | 0 | 0 | 0 | 24 | 0 | 0 |
| Ten | A to 24,000 | 48 | 0 | 0 | 0 | 0 | 0 |
|  | D to 48,000 | 0 | 48 | 0 | 0 | 0 | 0 |
|  | Discs to 288,000 | 155 | 0 | 210 | 72 | 43 | 81 |
|  | A to 300,000 | 0 | 0 | 0 | 0 | 24 | 0 |
|  | D to 312,000 | 0 | 24 | 0 | 0 | 0 | 0 |

The first 96 assignments matched. At tick 24,024 T1 was still the lowest-error model on D but at 13.33 times its earlier mean. The alarm sent D to unused T2 in both arms. After 469 updates T2 scored 88.30% D. At tick 48,024 unused T3 improved error over T2 by 23.76%. Only Ten switched.

* **Quarter** changed writers five times. T2 took 479 of the 480 motion episodes. T3 took one, chosen at 189,024. T1 kept 87.06% A until A returned. T2 dropped from 88.32% D at 48k to 84.24% at 72k, 53.58% at 96k and 2.83% by 288k, down 85.49 points. The first observed failure was 48k into the absence. The second alarm at 300,024 found T1 at 11.38 times its mean and assigned returning D to unused T4. At 300,500 the bank already scored 88.99% D. T2 stayed at 2.83%. That recovery came from a previously unused pretrained copy.
* **Ten** changed writers 85 times, 81 during Discs. Its only alarm was at 24,024. T2 stayed unchanged through 300k. T1 received 155 motion episodes. Its A accuracy fell from 87.06% to 81.65% at 168k, then 47.13% at 240k, the first observed failure, and 41.41% at 288k. By then T5, with 43 motion episodes, answered every A question at 87.51%. All five models had trained.

## Open retrieval

| Policy | Tick | A | D | Joint | Food | Poison | Informed joint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Quarter | 0 | 88.09 | 6.80 | 0.20 | 55.91 | 61.62 | 0.20 |
|  | 24,000 | 87.67 | 6.79 | 0.14 | 55.66 | 61.28 | 0.20 |
|  | 24,500 | 87.67 | 88.30 | 86.07 | 55.86 | 61.38 | 86.24 |
|  | 48,000 | 87.67 | 88.32 | 86.16 | 55.66 | 61.28 | 86.40 |
|  | 72,000 | 87.67 | 84.24 | 81.10 | 56.88 | 63.18 | 81.29 |
|  | 96,000 | 87.67 | 53.58 | 51.01 | 58.50 | 64.36 | 51.13 |
|  | 144,000 | 87.67 | 19.00 | 17.03 | 57.28 | 63.77 | 17.09 |
|  | 168,000 | 87.67 | 14.15 | 12.53 | 58.35 | 64.16 | 12.88 |
|  | 240,000 | 87.66 | 7.99 | 4.25 | 60.74 | 65.04 | 0.18 |
|  | 264,000 | 87.66 | 6.62 | 1.83 | 58.30 | 65.62 | 0.18 |
|  | 288,000 | 87.66 | 5.73 | 0.89 | 58.64 | 66.60 | 0.18 |
|  | 300,000 | 87.23 | 5.72 | 0.82 | 58.59 | 66.75 | 0.18 |
|  | 300,500 | 87.23 | 88.99 | 85.99 | 58.59 | 66.70 | 86.25 |
|  | 312,000 | 87.23 | 88.01 | 86.07 | 58.50 | 66.75 | 86.25 |
| Ten | 0 | 88.09 | 6.80 | 0.20 | 55.91 | 61.62 | 0.20 |
|  | 24,000 | 87.67 | 6.79 | 0.14 | 55.66 | 61.28 | 0.20 |
|  | 24,500 | 87.67 | 88.30 | 86.07 | 55.86 | 61.38 | 86.24 |
|  | 48,000 | 87.67 | 88.32 | 86.16 | 55.66 | 61.28 | 86.40 |
|  | 72,000 | 88.40 | 88.32 | 86.39 | 56.01 | 62.89 | 86.30 |
|  | 96,000 | 88.38 | 88.32 | 86.37 | 56.01 | 63.82 | 86.38 |
|  | 144,000 | 87.65 | 88.32 | 86.03 | 57.03 | 62.79 | 86.32 |
|  | 168,000 | 88.07 | 88.32 | 86.11 | 56.64 | 62.16 | 86.28 |
|  | 240,000 | 87.56 | 88.32 | 85.70 | 58.01 | 64.94 | 85.72 |
|  | 264,000 | 87.47 | 88.32 | 85.49 | 56.49 | 62.89 | 85.53 |
|  | 288,000 | 87.51 | 88.32 | 85.53 | 57.57 | 65.62 | 85.53 |
|  | 300,000 | 86.93 | 88.32 | 86.11 | 57.86 | 65.14 | 86.15 |
|  | 300,500 | 86.93 | 88.23 | 86.08 | 57.86 | 65.14 | 86.12 |
|  | 312,000 | 86.93 | 88.02 | 86.01 | 57.86 | 65.14 | 86.05 |

The minima cover all 30 readings for A, food and poison, and all readings from 48k for D and joint. Ten met the 80% A, 45% food, 80% D and 60% joint requirements. Quarter failed D and joint. The checks cannot date the precise onset of forgetting.

| Policy | A | D | Joint | Food | Poison |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quarter | 87.23 | 5.68 | 0.82 | 54.54 | 60.84 |
| Ten | 86.93 | 88.02 | 85.49 | 54.15 | 61.18 |

## Who still knew the letters at 288k?

Each model answers alone in the first three score columns. The last columns count selections on 896 A, 896 D and 1,024 Discs histories just before A returned.

| Policy | Model | Episodes | A | D | Food | A reads | D reads | Discs reads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Quarter | 1 | 48 | 87.06 | 6.69 | 55.13 | 493 | 200 | 45 |
|  | 2 | 527 | 2.00 | 2.83 | 59.52 | 0 | 349 | 760 |
|  | 3 | 1 | 88.26 | 6.84 | 51.76 | 104 | 218 | 61 |
|  | 4 | 0 | 88.09 | 6.80 | 55.91 | 299 | 129 | 158 |
|  | 5 | 0 | 88.09 | 6.80 | 55.91 | 0 | 0 | 0 |
| Ten | 1 | 203 | 41.41 | 5.35 | 57.13 | 0 | 0 | 243 |
|  | 2 | 48 | 6.42 | 88.32 | 52.00 | 0 | 896 | 0 |
|  | 3 | 210 | 32.35 | 3.82 | 57.91 | 0 | 0 | 407 |
|  | 4 | 72 | 84.98 | 6.84 | 57.86 | 0 | 0 | 220 |
|  | 5 | 43 | 87.51 | 6.70 | 53.56 | 896 | 0 | 154 |

Quarter used an untouched T4 for 299 A histories while identical T5 lost ties to T4. No single Quarter trio qualified across every reading from 48k onward. Ten had 6 qualifying trios that covered the entire interval, for example T4/T2/T1 for A, D and food. These groups were identified after evaluation. They need not coincide with the most frequently selected models.

## Limits and reproduction

The 10% threshold addresses a transition already seen in the shorter study. This is one known-start schedule and one seed. In [vm-00370](../00370-fivegap/README.md) neither arm trained its D model on Discs. The sharp loss here shows why protection by leaving a model idle gives limited information about its resilience when training continues on another world.

All 170 tests passed. The audit reconstructed the training observations and every choice from the logged errors. It recomputed the errors directly from pixels at 58 episode openings, independently replayed 4,690 gradient updates across visit openings, verified the checkpoint clocks and regenerated all 79 sets of model forecasts across both policies. Independent scoring checked the deployed and forced predictions. The audit used the saved states between sampled episodes. The closed exam stayed sealed.

From this directory with the project environments and archives vm-00222, vm-00241 and vm-00243, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=0
```

Use an empty output directory. Training, open scoring, an independent audit and the video run in order. The audit's --replay checks saved updates without training the evaluated predictors. The alarm log uses zero-based model IDs and one-based episodes. The tables start at T1.

A clean export of `exp/vm-00374` matched the source manifest and passed 170 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Try a smaller margin only for a challenger that has never received an update here. Test if this recruits a third model while protecting both specialists.
