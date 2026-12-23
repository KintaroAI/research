# vm-00387 · One of five Transformers learned D while three kept A

**Complete · 2026-12-22.** Source `exp/vm-00387` · [Plan](../tasks/00402-fiveatlas.md) · [Comparison](../dev/fiveatlas.py) · [Independent checks](../dev/fiveatlas_check.py) · [Repeat check](../dev/fiveatlas_repeat.py) · [Movie](../dev/fiveatlas_media.py) · [Training](../dev/livefive.py) · [Sparse updates](../dev/liveonce.py) · [Makefile](Makefile)

On all three 48,000-tick recordings, a predictor learned the new rule while three others kept the old rule above 80% at every check. The simplest successful schedule made one update every 16 ticks and required over 25% lower prediction error to switch. With the same switching margin, learning every tick failed on all three recordings. Random assignment also failed on the recording where we tested it.

[Explore all 40 runs and 606 checkpoints](/home/user/data/research/visual-motor-agent/exp_00387/comparison.html) · [Page template](../dev/fiveatlas.html)

[Watch the 108-second comparison](/home/user/data/research/visual-motor-agent/exp_00387/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00387/summary.json)

![Retention under three schedules, the long absence and the five final predictors](images/accuracy.png)

## What each model sees

The old worlds were A, which shifts letters on a board, and Discs, where objects move. D is an unseen substitution rule. A and D can show exactly the same final board with different histories and different futures. These are visual predictions, with no text tokens or language supervision.

Five independent 2,699,200-parameter Transformers each started with the A and Discs weights and AdamW history from [vm-00241](../00241-discs/README.md) at 960k ticks. The exception, [vm-00371](../00371-distinctfive/README.md), used five checkpoints from that same pretraining trajectory. The shared [vm-00222](../00222-duration/README.md) encoder and decoder stayed frozen. Training had no replay, task labels or signals telling it when the world changed. World labels used for the figures are offline annotations.

On uninterrupted recordings all five models predict eight new frames from 24 observations. The incumbent supplies the forecast before the answer arrives. Every 16 ticks, except every eight in vm-00385, compare the five completed forecasts by latent plus pixel mean squared error. Greedy chooses the smallest. Quarter switches only if a challenger cuts error by more than 25%. A random control ignores the errors. The chosen model is eligible to learn at 0.00003 and supplies the next forecast. No later choice changes the forecast already delivered.

## What to compare

**Live** measures the delivered predictions across the entire recording, including early learning. We score windows with all 32 frames inside a single world. The immediate transition and very short visits are underrepresented.

**Open** tests the saved group on separate histories. On each question the reader compares predictions of frames 17–24 from the first 16 frames, then the best model uses all 24 to predict the next eight. This reader starts afresh regardless of training policy. A and D each measure 14,336 letters at +7. Joint is the fraction of 13,349 conflicting cells correct under both rules. Food and poison each measure 2,048 Discs objects within two pixels at +8.

**Group pass** requires A ≥80% and food ≥45% at every saved reading. At and after the deadline D must also reach 80%, joint 60%, with a qualifying assignment to three distinct models for A, D and food. These models may change. A fixed trio must cover all late checks in the same roles. We count a model as keeping A only when it scores ≥80% on its own at every check. The individual goals in some studies are stricter. All scores are percentages.

## Hidden changes across three recordings

Open readings were at 0, 500, 1k, 3k, 6k, 12k, 24k, 36k and 48k. The table shows the lowest A, food and poison at any check and the lowest D and joint from 24k. Kept A counts individual predictors. All rows use the same 25% margin.

| Seed | vm | Updates | Count | A | D | Joint | Food | Poison | Kept A | Group |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 324 | 372 | Every tick | 47,969 | 7.09 | 65.12 | 4.60 | 51.46 | 61.18 | 0 | Miss |
|  | 376 | Pause on loss | 45,904 | 85.13 | 87.19 | 85.48 | 51.03 | 60.64 | 0 | Pass |
|  | 377 | Every 16 | 2,999 | 87.70 | 86.30 | 84.99 | 55.91 | 61.62 | 3 | Pass |
| 321 | 373 | Every tick | 47,969 | 76.96 | 75.98 | 69.59 | 54.25 | 61.62 | 0 | Miss |
|  | 379 | Pause on loss | 45,743 | 85.56 | 83.00 | 80.21 | 52.83 | 61.18 | 3 | Pass |
|  | 381 | Every 16 | 2,999 | 86.56 | 86.87 | 85.92 | 55.91 | 61.52 | 3 | Pass |
| 395 | 380 | Every tick | 47,969 | 13.25 | 87.72 | 79.56 | 53.17 | 60.99 | 0 | Miss |
|  | 380 | Pause on loss | 45,771 | 84.92 | 80.52 | 78.10 | 53.47 | 60.16 | 3 | Pass |
|  | 383 | Every 16 | 2,999 | 80.76 | 88.04 | 79.28 | 55.57 | 61.62 | 3 | Pass |

* **Every tick** took 47,969 overlapping updates. It could recover after large temporary losses. On recording 324 the best individual A score at 24k was only 8.14%. At 48k the group had recovered to 84.82% joint.
* **Pause on loss** kept a high-loss update and skipped the following seven whenever loss exceeded 0.10. It passed on all three recordings, with better live D than the 16-tick schedule. No one model kept A throughout on 324. The threshold was chosen after inspecting that recording. We fixed 395 before the first measurements on it. Both 324 and 321 had been used previously.
* **Every 16** applied only the gradient for the just-scored window. This used 2,999 updates, 93.75% fewer than the full schedule. Five competing forward passes still run at every decision. All three recordings had nine fixed trios apiece. These results make it our baseline when we want stable individual models and fewer updates.

### Acquisition and retention with one update per decision

| Seed | First pass | A at 48k | D at 48k | Joint at 48k | Food at 48k | Poison at 48k | Live A | Live D |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 324 | 6,000 | 88.83 | 88.25 | 86.55 | 57.13 | 64.84 | 87.79 | 84.40 |
| 321 | 12,000 | 88.15 | 89.63 | 86.49 | 58.45 | 64.26 | 88.05 | 84.61 |
| 395 | 12,000 | 84.59 | 88.04 | 82.92 | 58.15 | 63.48 | 88.24 | 84.91 |

First pass gives the first check to satisfy all four score thresholds. T2 began at 6.80% D. It received 3,273 of the 3,281 D updates with a fully D window across the three recordings. Some updates spanned transitions. T2 lost A, while T3, T4 and T5 kept it. No other predictor exceeded 6.90% on D at any saved point in these three runs. Below, each individual score forces the selected Transformer to answer the whole test. The live motion columns give pixel MSE × 1,000 over all eight predicted frames, compared with repeating the last input.

| Seed | T2 final A | T2 final D | T3 min A | T4 min A | T5 min A | Live motion | Copy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 324 | 6.35 | 88.25 | 87.38 | 85.08 | 88.09 | 3.70 | 12.98 |
| 321 | 6.45 | 89.63 | 87.35 | 86.36 | 86.87 | 3.74 | 13.26 |
| 395 | 6.55 | 88.04 | 81.57 | 87.36 | 87.66 | 4.22 | 13.19 |

### Did the models switch within a world?

| Seed | Writer changes | Same world between decisions | Full windows | T2 on A visits | T2 on D visits | T2 on Discs visits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 324 | 159 | 47 | 5 / 2,503 | 1 / 77 | 76 / 77 | 12 / 16 |
| 321 | 180 | 63 | 20 / 2,494 | 1 / 79 | 78 / 80 | 16 / 16 |
| 395 | 158 | 43 | 4 / 2,511 | 1 / 75 | 76 / 77 | 11 / 16 |

The first count includes all changes. The second excludes intervening world changes but can still include a response to an earlier transition. Full windows counts changes between consecutive decisions whose two 32-frame windows both fit in one visit, divided by the number of such pairs. There were **29 switches in 7,508 pairs**, none in D. Greedy on the same sparse schedule had 1,084 switches in those pairs.

The model supplying the forecast is one decision behind the choice of writer. The supplier changed 51 times over those same pairs, once in D. The last columns count visits where T2 actually supplied every fully contained forecast. The denominator excludes visits without a single such forecast. T2 supplied all of them in 230 of 234 eligible D visits, 3 of 231 A visits and 39 of 48 Discs visits. T2 separated the two letter rules and often also handled motion. The chart samples the world at decision time. For example a 12-tick A visit on 395 fell between decisions. Visit statistics use every frame.

## What failed or cost more

* On 324, [random writers](../00384-blindonce/README.md) trained on exactly the same 2,999 windows reached 10.30% final joint with a new draw each decision and 37.85% with one draw held for 16 decisions. The [error-selected runs](../00377-liveonce/README.md) reached 86.40% and 86.55%. Both [full-rate random controls](../00378-blindfive/README.md) also failed. One random sequence and one recording limit the comparison.
* The [31-tick pause after a switch](../00375-livepause/README.md) failed both ways. [Delaying sparse training by eight ticks](../00382-lateonce/README.md) passed both ways on 324. The exact match between a scored window and a training window appears unnecessary there.
* [Doubling decision frequency](../00385-strideeight/README.md) to every eight ticks raised live D from 84.40% to 86.92% on matched questions with Quarter. The two schedules first passed at the same 6k check. The faster run used 5,997 updates and dipped to 80.98% open A.
* [Greedy on 321](../00381-onceagain/README.md) with one update every 16 ticks missed A at 24k with 77.19% while T3 still knew A at 87.90%. Group access can fail even with three fixed trios. Conversely [full-rate Greedy](../00373-liveagain/README.md) passed on 321 with no fixed trio and no single model keeping A throughout.

## Known episode starts and the long absence

These are separate tests. Each 500-tick episode starts explicitly. A 16-to-8 decision at frame 24 selects one writer for 469 updates. The deadline is 48k except in the [D-first study](../00368-dstart/README.md), where it is 24k. Seven studies reused three episode sequences from one generator seed. The other 13 studies used the three uninterrupted recordings above. The 40 runs are paired comparisons with repeated inputs.

In [vm-00374](../00374-alarmgap/README.md) and [vm-00386](../00386-sparegap/README.md) an alarm could redirect unusually high error. T1 practiced A, then T2 learned D. During 240k ticks of Discs, the 25% rule sent 479 of 480 episodes to T2 and D fell from 88.32% to 2.83%. A global 10% margin preserved D and passed the group test but T1 fell to 41.41% A. Requiring only 10% for an unused challenger and 25% or 50% otherwise protected both writers. T3–T5 took all 480 Discs episodes. T1 and T2 still had 87.06% A and 88.32% D before their returns. All spare models had been used by the end.

## Verification and limitations

The collector verifies 63 input files against the source manifests. The audit checks those inputs and 606 individual test files, recomputes eligibility, traces assignments and independently aligns visits. The comparison page works locally with the data folder layout. Desktop and mobile checks cover all 40 policies, all score readings and the three visit rows of every live policy.

We independently exported the original Git tags, checked source manifests, retrained both policies in each study, scored them and regenerated their media on the same hardware. The table counts files compared byte for byte with the original manifests. Logs and copies of source files are excluded.

| Study | Generated files | Weight sets | Moment sets | Forecast sets |
| --- | ---: | ---: | ---: | ---: |
| vm-00377 | 191 | 61 | 23 | 61 |
| vm-00380 | 186 | 56 | 26 | 56 |
| vm-00381 | 194 | 62 | 24 | 62 |
| vm-00383 | 191 | 60 | 25 | 60 |

Exact reproduction gives no additional samples. The uninterrupted recordings all start on A, the identical initial models favor the first index in ties, and model numbers depend on that order. We used one pretraining trajectory, one letter substitution rule, repeated open questions and just three recording seeds. The exam stayed sealed. We cannot infer indefinite retention, stability with an unfrozen encoder or performance once the five predictors are saturated.

From this directory with the project environments and archives vm-00306, vm-00309 and vm-00367 through vm-00386, run

```sh
export OUT="$(mktemp -d)"
make test run
```

This CPU comparison reuses saved measurements. Open comparison.html from the output directory. The links expect sibling exp_00NNN folders. To repeat training, export each source tag, run its Makefile in an empty output directory with the original inputs and hardware, then run the project Python on ../dev/fiveatlas_repeat.py with the original archive and fresh directory as its two arguments.

A clean export of `exp/vm-00387` matched the source manifest and passed 28 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Keep the 16-tick schedule and 25% switching margin fixed. Start an unseen, longer uninterrupted recording on D. Measure all five models before A returns and compare the actual delivered forecasts with the open reader. This tests whether the separation survives a different first world.
