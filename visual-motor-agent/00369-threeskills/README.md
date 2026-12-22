# vm-00369 · A large prediction error can protect the Transformer that learned A

**Complete · 2026-12-22.** Source `exp/vm-00369` · [Plan](../tasks/00384-threeskills.md) · [Policy and audit](../dev/threeskills.py) · [Training control](../dev/five_train.py) · [Scoring](../dev/five_eval.py) · [Checks](../dev/five_check.py) · [Movie](../dev/five_media.py) · [Makefile](Makefile)

The alarm passed the stricter retention test. It moved the first D episode to T2. T1 stayed at 87.06% A throughout the absence, compared with 6.29% after the first D episode without the alarm. The trade-off came later. T2 also trained on Discs and lost 4.08 points of D before D returned.

[Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00369/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00369/summary.json)

![Retention of the original A writer and acquisition of D](images/accuracy.png)

## One change to who learns

In [vm-00367](../00367-five/README.md) both policies kept A accessible but the D winner lost its own A skill. Here we tested whether the original A writer could stay at or above 80% A through both D and Discs, while a different trained model reached 80% D within the first 24,000 D ticks and stayed there until D returned. We kept the original deployed thresholds too.

Each policy started with five independent 2,699,200-parameter Transformers, all copied from the same vm-00241 checkpoint at 960,000 ticks. Each inherited 900,480 AdamW updates, including moments. The predictors knew A and moving Discs. They had never trained on D. Vision from vm-00222 stayed frozen. Together the five sets of weights and moments take about 162 MB in float32 before vision and working memory.

Each 500-tick episode has a known start. The router receives neither the world ID nor the visit boundaries. Each predictor uses the first 16 frames to forecast the next eight. At frame 24 we can measure the sum of latent and pixel mean squared errors. Quarter keeps the writer unless another reduces error by more than 25%. Alarm starts with the same proposal and may override it. When seeking the best candidate, ties go to the lowest index. The margin rule still favors the incumbent. Only the selected Transformer learns, once per completed 24-to-8 window, 469 updates per episode at learning rate 0.00003. There is no training replay. Both policies see the same seed-1 episodes on an RTX 4090.

For each separate open test history, both policies select the minimum-error predictor afresh using the observed suffix. This evaluates access with 24 frames of context. The training writer can differ. No future target enters that choice. The test then asks for eight new frames. A shifts letters and D substitutes letters on boards with the same final view. Each letter score counts 14,336 cells at +7. Joint requires both forecasts correct on the 13,349 cells where the answers differ. Food and poison count 2,048 objects each within two pixels at +8. All scores below are percentages. Informed joint uses the best individual model for each letter rule selected with the test answers, for diagnosis only.

Alarm tracks each model's mean opening error over its own assigned episodes. After at least 32 assignments an error strictly above three times that prior mean triggers a search. Take the lowest-error trained alternative with at least 32 assignments and a normal error for itself. Otherwise use the first untouched model if available. With neither, keep the proposal. The history length and multiplier come from vm-00293. No current episode enters its own baseline.

## The one alarm

The first 48 assignments, training losses and model hashes matched exactly across policies, along with opening evidence through episode 49. The new run of Quarter reproduced the vm-00367 control. At tick 24,024 T1 had the smallest error at 0.255753 versus 0.257114 for the others. Yet its own mean was only 0.019189. That 13.33-fold jump assigned D to the first untouched model, T2. No other alarm fired. [Event and primary checks](/home/user/data/research/visual-motor-agent/exp_00369/alarm.json) use zero-based model IDs and one-based episode numbers.

| Policy | Visit | T1 | T2 | T3 | T4 | T5 | Within-visit switches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Quarter | A to 24,000 | 48 | 0 | 0 | 0 | 0 | 0 |
|  | D to 48,000 | 48 | 0 | 0 | 0 | 0 | 0 |
|  | Discs to 72,000 | 0 | 48 | 0 | 0 | 0 | 0 |
|  | A to 84,000 | 0 | 0 | 24 | 0 | 0 | 0 |
|  | D to 96,000 | 24 | 0 | 0 | 0 | 0 | 0 |
| Alarm | A to 24,000 | 48 | 0 | 0 | 0 | 0 | 0 |
|  | D to 48,000 | 0 | 48 | 0 | 0 | 0 | 0 |
|  | Discs to 72,000 | 0 | 48 | 0 | 0 | 0 | 0 |
|  | A to 84,000 | 24 | 0 | 0 | 0 | 0 | 0 |
|  | D to 96,000 | 0 | 24 | 0 | 0 | 0 | 0 |

Each policy made 90,048 updates and changed writers three times. All changes came between visits. Quarter's T1 dropped below 80% A on every one of the ten readings from 24,500 to 72,000. Alarm's T1 stayed unchanged at 87.06%. Alarm's T2 gave up its own A, falling from 88.09% to 6.37% as it reached 88.30% D on the first check. The alarm decided which model paid the cost.

## What happened to D?

| Policy | Tick | A | D | Joint | Food | Poison | Informed joint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Quarter | 0 | 88.09 | 6.80 | 0.20 | 55.91 | 61.62 | 0.20 |
|  | 24,000 | 87.67 | 6.79 | 0.14 | 55.71 | 61.23 | 0.20 |
|  | 24,500 | 88.09 | 88.07 | 86.16 | 55.86 | 61.57 | 86.16 |
|  | 48,000 | 88.09 | 88.29 | 86.40 | 55.81 | 61.67 | 86.40 |
|  | 48,500 | 88.25 | 88.29 | 86.44 | 55.96 | 61.62 | 86.40 |
|  | 72,000 | 88.06 | 88.29 | 86.37 | 57.18 | 64.01 | 86.40 |
|  | 84,000 | 87.52 | 88.29 | 86.26 | 56.88 | 63.96 | 86.40 |
|  | 84,500 | 87.52 | 88.04 | 86.19 | 56.88 | 63.96 | 86.31 |
|  | 96,000 | 87.52 | 88.19 | 86.13 | 56.88 | 63.96 | 86.25 |
| Alarm | 0 | 88.09 | 6.80 | 0.20 | 55.91 | 61.62 | 0.20 |
|  | 24,000 | 87.67 | 6.79 | 0.14 | 55.71 | 61.23 | 0.20 |
|  | 24,500 | 87.67 | 88.30 | 86.07 | 55.91 | 61.33 | 86.24 |
|  | 48,000 | 87.67 | 88.32 | 86.16 | 55.71 | 61.23 | 86.40 |
|  | 48,500 | 87.67 | 89.66 | 86.26 | 55.27 | 60.79 | 86.48 |
|  | 72,000 | 87.67 | 84.24 | 81.10 | 56.93 | 63.18 | 81.29 |
|  | 84,000 | 87.21 | 84.24 | 81.08 | 57.03 | 63.57 | 81.29 |
|  | 84,500 | 87.21 | 88.64 | 86.14 | 57.03 | 63.92 | 86.36 |
|  | 96,000 | 87.21 | 88.13 | 86.10 | 56.01 | 64.11 | 86.31 |

At the Discs opening, an unused model scored 0.017231 versus T2's 0.022601, a 23.76% reduction. The margin kept T2. It took all 22,512 Discs updates. Its D score rose from 88.32% to 89.66% briefly, then fell to 84.24% by the end of Discs. It stayed there until D came back, reaching 88.64% 500 ticks later. D always chose T2 on all 896 open histories from 24,500. This dip reflects a change to the predictor itself.

The following are the lowest scheduled scores, with A, food and poison from the start and D and joint from 48,000. Neither policy missed any deployed requirement, 80% A and D, 60% joint and 45% food. Both first cleared all four by 24,500. The planned checks can miss dips between them.

| Policy | A | D | Joint | Food | Poison |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quarter | 87.51 | 88.04 | 86.13 | 54.25 | 61.23 |
| Alarm | 87.21 | 84.24 | 81.08 | 54.59 | 60.79 |

## Access before D returned

Forced accuracies and actual reads at tick 84,000. There were 896 questions per letter rule and 1,024 Discs histories.

| Policy | Model | Episodes | A | D | Food | A reads | D reads | Discs reads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Quarter | 1 | 96 | 6.49 | 88.29 | 46.53 | 0 | 896 | 0 |
|  | 2 | 48 | 87.81 | 6.82 | 56.45 | 119 | 0 | 658 |
|  | 3 | 24 | 86.98 | 6.71 | 56.10 | 497 | 0 | 175 |
|  | 4 | 0 | 88.09 | 6.80 | 55.91 | 280 | 0 | 191 |
|  | 5 | 0 | 88.09 | 6.80 | 55.91 | 0 | 0 | 0 |
| Alarm | 1 | 72 | 86.92 | 6.67 | 55.42 | 573 | 0 | 15 |
|  | 2 | 96 | 6.41 | 84.24 | 55.76 | 0 | 896 | 683 |
|  | 3 | 0 | 88.09 | 6.80 | 55.91 | 323 | 0 | 326 |
|  | 4 | 0 | 88.09 | 6.80 | 55.91 | 0 | 0 | 0 |
|  | 5 | 0 | 88.09 | 6.80 | 55.91 | 0 | 0 | 0 |

Only two models in Alarm received updates. At 72,000 before A practice resumed, T1 supplied 498 A forecasts, and untouched T3 supplied 398. At 96,000 T3 still supplied 323 A and 607 Discs forecasts. T4 and T5 were identical to T3 and lost ties. T1/T2/T3 met all the distinct A/D/food requirements at every late check, including joint for the first two. The third was a pretrained fallback. Neither policy produced a single model above 0.64% joint after D arrived.

## Limits and reproduction

The alarm has one observed trigger on a previously studied transition. This is a mechanism test on one seed. An unfamiliar world could arrive before 32 episodes, close in error to the previous world, or after the five models have all trained. These cases remain open.

All 164 tests passed. The audit reconstructed the training observations and every choice from the logged errors. It recomputed the errors directly from pixels at 46 episode openings, independently replayed 4,690 gradient updates across visit openings, verified the checkpoint clocks and regenerated all 48 sets of model forecasts across both policies. Independent scoring checked the deployed and forced predictions. The audit used the saved states between sampled episodes. The closed exam stayed sealed.

From this directory with the project environments and archives vm-00222, vm-00241 and vm-00243, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

Use an empty output directory. Training, open scoring, an independent audit and the video run in order. The audit's --replay checks saved updates without training the evaluated predictors. The recorded movie separates training assignments from example forecasts.

A clean export of `exp/vm-00369` matched the source manifest and passed 164 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Stress D with a much longer Discs visit. Compare the 25% and previously studied 10% margins with the same alarm to check whether letting another Transformer take motion preserves D.
