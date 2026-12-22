# vm-00367 · Five competing Transformers keep two skills and acquire a third

**Complete · 2026-12-22.** Source `exp/vm-00367` · [Plan](../tasks/00382-five.md) · [Training](../dev/five_train.py) · [Scoring](../dev/five_eval.py) · [Audit](../dev/five_check.py) · [Movie](../dev/five_media.py) · [Makefile](Makefile)

Both training policies passed by the first reading after D appeared, 500 ticks later. The D specialist lost about 81 percentage points on A in those 469 updates. Other copies preserved A. With the lowest-error policy, two of those copies had already trained on A. With a 25% switching margin, after D arrived every A forecast initially came from an untouched copy.

[Watch training choices and example forecasts](/home/user/data/research/visual-motor-agent/exp_00367/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00367/summary.json)

![Open accuracy through five visits and training allocations](images/accuracy.png)

## Can specialization protect the bank?

Following vm-00281 and vm-00285, we asked whether frequent switching and long assignments can both preserve old skills. We started with A to let a model gain experience before the new rule appeared.

Each policy started with five independent 2,699,200-parameter Transformers, all copied from the same vm-00241 checkpoint at 960,000 ticks. Each inherited 900,480 AdamW updates, including moments. The predictors knew A and moving Discs. They had never trained on D. Vision from vm-00222 stayed frozen. Together the five sets of weights and moments take about 162 MB in float32 before vision and working memory.

Each 500-tick episode has a known start. The router receives neither the world ID nor the visit boundaries. Each predictor uses the first 16 frames to forecast the next eight. At frame 24 we can measure the sum of latent and pixel mean squared errors. Greedy selects the smallest total every time. Quarter keeps the previous writer unless another reduces its error by more than 25%. When seeking the best candidate, ties go to the lowest index. The margin rule still favors the incumbent. Only the selected Transformer learns, once per completed 24-to-8 window, 469 updates per episode at learning rate 0.00003. There is no training replay. Both policies see the same seed-1 episodes on an RTX 4090.

For each separate open test history, both policies select the minimum-error predictor afresh using the observed suffix. This evaluates access with 24 frames of context. The training writer can differ. No future target enters that choice. The test then asks for eight new frames. A shifts letters and D substitutes letters on boards with the same final view. Each letter score counts 14,336 cells at +7. Joint requires both forecasts correct on the 13,349 cells where the answers differ. Food and poison count 2,048 objects each within two pixels at +8. All scores below are percentages. Informed joint uses the best individual model for each letter rule selected with the test answers, for diagnosis only.

## What changed during training?

| Policy | Visit | T1 | T2 | T3 | T4 | T5 | Within-visit switches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | A to 24,000 | 16 | 15 | 17 | 0 | 0 | 23 |
|  | D to 48,000 | 0 | 48 | 0 | 0 | 0 | 0 |
|  | Discs to 72,000 | 3 | 0 | 7 | 23 | 15 | 29 |
|  | A to 84,000 | 24 | 0 | 0 | 0 | 0 | 0 |
|  | D to 96,000 | 0 | 24 | 0 | 0 | 0 | 0 |
| Quarter | A to 24,000 | 48 | 0 | 0 | 0 | 0 | 0 |
|  | D to 48,000 | 48 | 0 | 0 | 0 | 0 | 0 |
|  | Discs to 72,000 | 0 | 48 | 0 | 0 | 0 | 0 |
|  | A to 84,000 | 0 | 0 | 24 | 0 | 0 | 0 |
|  | D to 96,000 | 24 | 0 | 0 | 0 | 0 | 0 |

The cells count episodes assigned to each Transformer. There were 192 episodes and 90,048 updates per policy. Greedy switched 55 times, including 52 within visits. Quarter switched three times, all between visits. Both gave every D episode to a single Transformer that had just learned A.

## What could the router retrieve?

| Policy | Tick | A | D | Joint | Food | Poison | Informed joint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 0 | 88.09 | 6.80 | 0.20 | 55.91 | 61.62 | 0.20 |
|  | 24,000 | 87.65 | 6.68 | 0.14 | 56.54 | 63.38 | 0.20 |
|  | 24,500 | 87.78 | 88.23 | 86.14 | 56.74 | 63.33 | 86.24 |
|  | 48,000 | 87.78 | 88.39 | 86.28 | 56.74 | 63.33 | 86.43 |
|  | 72,000 | 87.27 | 88.39 | 86.13 | 56.15 | 64.45 | 86.40 |
|  | 84,000 | 87.06 | 88.39 | 86.18 | 56.64 | 64.65 | 86.40 |
|  | 96,000 | 87.06 | 88.20 | 86.08 | 56.64 | 64.65 | 86.22 |
| Quarter | 0 | 88.09 | 6.80 | 0.20 | 55.91 | 61.62 | 0.20 |
|  | 24,000 | 87.67 | 6.79 | 0.14 | 55.71 | 61.23 | 0.20 |
|  | 24,500 | 88.09 | 88.07 | 86.16 | 55.86 | 61.57 | 86.16 |
|  | 48,000 | 88.09 | 88.29 | 86.40 | 55.81 | 61.67 | 86.40 |
|  | 72,000 | 88.06 | 88.29 | 86.37 | 57.18 | 64.01 | 86.40 |
|  | 84,000 | 87.52 | 88.29 | 86.26 | 56.88 | 63.96 | 86.40 |
|  | 96,000 | 87.52 | 88.19 | 86.13 | 56.88 | 63.96 | 86.25 |

Minimum deployed score at the 24 scheduled checks, using A and food from the start and D and joint from the end of the first D visit at 48,000. Poison is shown throughout. There were no measured failures against the respective 80%, 45%, 80% and 60% thresholds. The checks cannot rule out shorter dips.

| Policy | A | D | Joint | Food | Poison |
| --- | ---: | ---: | ---: | ---: | ---: |
| Greedy | 87.06 | 88.04 | 86.08 | 51.95 | 59.86 |
| Quarter | 87.51 | 88.04 | 86.13 | 54.25 | 61.23 |

At every check from 24,500 onward all 896 D histories chose the same model, Greedy T2 or Quarter T1. Neither received an A test history after that point. Their weights stayed identical to their own 48,000-tick weights through 84,000. D survived 36,000 ticks away before it received any new practice.

## Which models retained the skills?

Just before D returned at 84,000 ticks, forced accuracy measures each model alone. Reads count how often it actually supplied the forecast out of 896, 896 and 1,024 histories respectively.

| Policy | Model | Episodes | A | D | Food | A reads | D reads | Discs reads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 1 | 43 | 86.98 | 6.72 | 53.61 | 566 | 0 | 151 |
|  | 2 | 63 | 6.47 | 88.39 | 49.76 | 0 | 896 | 0 |
|  | 3 | 24 | 87.88 | 6.84 | 53.86 | 207 | 0 | 239 |
|  | 4 | 23 | 88.66 | 6.91 | 56.88 | 8 | 0 | 392 |
|  | 5 | 15 | 88.24 | 6.83 | 58.11 | 115 | 0 | 242 |
| Quarter | 1 | 96 | 6.49 | 88.29 | 46.53 | 0 | 896 | 0 |
|  | 2 | 48 | 87.81 | 6.82 | 56.45 | 119 | 0 | 658 |
|  | 3 | 24 | 86.98 | 6.71 | 56.10 | 497 | 0 | 175 |
|  | 4 | 0 | 88.09 | 6.80 | 55.91 | 280 | 0 | 191 |
|  | 5 | 0 | 88.09 | 6.80 | 55.91 | 0 | 0 | 0 |

Greedy T2 fell from 87.37% A to 6.34% in the first D episode. T1 and T3 still scored 86.94% and 86.87% at that check. All five eventually trained. Quarter T1 went from 87.06% A to 6.29%. From 24,500 through 48,000 T2, the first of its four untouched alternatives, supplied all A forecasts. T2 then trained on Discs and still scored 87.81% A at 72,000 before A returned. T4 and T5 never trained. T4 won ties between them. Even at the end T4 supplied 280 A and 191 Discs forecasts. Quarter T1 ended below the food threshold at 43.16%.

Using separate models for A, D and food, Greedy T1/T2/T3 and Quarter T3/T1/T2 each qualified at every check from 48,000 onward. This is a retrospective test of available skills. No single model scored above 0.51% joint after D arrived. The bank survived a conflict that its new specialist did not.

## Limits and reproduction

One seed, a large pretrained reserve, known episode starts and only three simple worlds limit this result. Accuracy on the open histories does not establish performance through an unannounced transition. D was novel to the predictors, though this task family has guided earlier experiments.

All 155 tests passed. The audit reconstructed the training observations and every choice from the logged errors. It recomputed the errors directly from pixels at 46 episode openings, independently replayed 4,690 gradient updates across visit openings, verified the checkpoint clocks and regenerated all 62 sets of model forecasts across both policies. Independent scoring checked the deployed and forced predictions. The audit used the saved states between sampled episodes. The closed exam stayed sealed.

From this directory with the project environments and archives vm-00222, vm-00241 and vm-00243, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

Use an empty output directory. Training, open scoring, an independent audit and the video run in order. The audit's --replay checks saved updates without training the evaluated predictors. The two policies can train concurrently with make -j2 train.

A clean export of `exp/vm-00367` matched the source manifest and passed 155 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Put D first, check the effect of a much longer Discs visit and test whether high prediction error can protect the particular model that practiced A.
