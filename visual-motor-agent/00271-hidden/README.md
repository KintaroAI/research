# vm-00271 · Can prediction error reveal a hidden rule change?

**Complete · 2026-12-21.** Source `exp/vm-00271` · [Plan](../tasks/00286-hidden.md) · [Previous experiment](../00270-stream/README.md) · [Makefile](Makefile)

**One wrong prediction was enough to recover the right path on all 14 switches after recruitment.** The two rules showed the same opening and required opposite answers. On the 11 switches after 6,000 windows, the predictor got 0 of 16 letters right on the first window and 16 of 16 on the second, every time. No weight update occurred between those predictions. The controller used the observed error to change which existing branch it trusted.

**Held-out joint accuracy reached 96.875% including the switch cost.** With the identical weights and feedback disabled, choosing a branch by the opening alone scored 0% joint. Visible openings reached 100%. Early learning was less stable, with 77 switches away from the correct path in the hidden run and two familiar examples assigned to the new branch.

[Watch all 15 changes](/home/user/data/research/visual-motor-agent/exp_00271/videos/forecast.mp4) · [Chart](/home/user/data/research/visual-motor-agent/exp_00271/images/accuracy.png) · [Live visits](/home/user/data/research/visual-motor-agent/exp_00271/visits.json) · [Open tests](/home/user/data/research/visual-motor-agent/exp_00271/summary.json)

![First four predictions at each change, selected path and held-out scores by checkpoint](images/accuracy.png)

## What changed

Two runs started from the same seed 1 [vm-00266 Budget](../00266-loop/README.md) calibration. Each saw the [vm-00270](../00270-stream/README.md) sequence of 63,000 windows, in 42 visits across six tasks. The rules R and N present two cue pages. At each of 16 positions the second cue moves one step forward or backward around a, b, c, d. After unrelated distractors, R answers m for forward and n for backward. N reverses those answers. S answers o and p. We score the rendered seventh future frame.

| Run | Familiar R | Reversed N | Separate rule S |
| --- | --- | --- | --- |
| Visible | e | f | g |
| Hidden | e | e | g |

Each opening is a page filled with the indicated letter, shown for four frames. Only the N opening changed. The two runs used identical targets throughout. Episode boundaries remained available. The model received no world label or switch notification. A and D were familiar letter transformations and O was first-page recall. Discs appeared only on the open test.

Within Hidden, the entire open input for each R example was byte-identical to its N counterpart. Every correct answer disagreed. A function of just that input cannot get both right. The learner can use what happened on previous episodes, but an unannounced change supplies no new evidence about the rule until an outcome arrives.

## How a mistake affects the next prediction

1. Start with the frozen predictor. Four consecutive unmatched histories can recruit an idle readout if they share a well-separated visual opening and their mean error exceeds 0.049716, four times the calibration mean. The new branch gets those four training examples. Their scored forecasts remain frozen.
2. For each learned opening remember one choice across visits and interruptions. Start with its new branch. Use that choice for the next matching episode and record the prediction before using the target.
3. After the eight target frames arrive, compute mean squared error in latent codes plus mean squared pixel error. If the active path exceeds the threshold, compare the other candidate on that history. Remember whichever had lower error. Ties keep the current choice.
4. Give the example to the spare if it wins or if both paths exceed the threshold. The latter rule lets a poorly trained branch improve. Accumulate four assigned examples before updating, keeping unfinished batches across visits. The default path never learns.

The two choices per key are the original predictor and that key's recruited readout on one frozen Transformer. The shared GRU and vision remain fixed. Each spare learns a 512-value post-opening recurrent state from zero with Adam at 0.003 and its own readout with Adam at 0.0002. No historical training examples were replayed. The test harness computes both candidates in advance up to the next possible update. Only above-threshold decisions consult the alternative. The comparison counts below describe the decision rule and do not measure compute savings.

## The first encounter was different

The first N visit began at window 633. Visible recruited slot 0 after window 636, using four N examples. Hidden recruited at **634**. Its last four histories shared the same opening even though their rules were **R, R, N, N**. The two large errors brought the four-example mean to 0.05740. This assigned two correctly predicted R examples to N's branch. Both runs recruited slot 3 after window 1,430 using four S examples.

All 24,000 N and 24,000 S examples were assigned to the intended branches in both runs. Each branch completed 6,000 updates. Hidden trained slot 0 on 23,998 N and two R examples, leaving N windows 59,701 and 59,702 queued at the end. No other assignments differed from their intended destination.

During acquisition a low-quality spare could lose to a poor default, then win again. We count a harmful revision when the current path was the intended one for the observed rule and feedback moved the key off it. This occurred 77 times in Hidden and 44 in Visible, all before 6k. Of those, 35 occurred in each run on the distinct S opening. These early revisions matter even with unambiguous markers.

| Entire stream | Visible | Hidden |
| --- | ---: | ---: |
| Comparisons after high error on a matched opening | 2,704 | 2,779 |
| Changes to a stored choice after feedback | 88 | 168 |
| Windows using the wrong path, including recruitment | 101 | 299 |
| R paired accuracy, 96,000 cells | 100.00% | 99.89% |
| N paired accuracy, 192,000 cells | 93.85% | 93.53% |
| S paired accuracy, 192,000 cells | 95.16% | 95.16% |

## First error and recovery on return

There were 15 changes between successive R and N visits, ignoring other tasks in between. Exclude the first N encounter to study reuse. In all 14 remaining changes Hidden selected the previous rule once, then used the intended path throughout the rest of the visit. Visible used the intended branch immediately. All four times the same R or N rule returned after an interruption, both runs stayed on the right path for all 8,240 windows. All nine S returns also used the intended path.

The next table counts individual errors among 16 glyphs per window. The late subset starts after global window 6,000, when the previous experiment first passed the open test. Only visits beginning in the indicated period enter these transition counts.

| Changed visits | Hidden first-window errors | Visible first-window errors | Hidden later errors | Visible later errors |
| --- | ---: | ---: | ---: | ---: |
| All 14 after recruitment | 220 / 224 | 8 / 224 | 7,868 / 425,760 | 7,313 / 425,760 |
| 11 after 6k | 176 / 176 | 0 / 176 | 2 / 379,728 | 2 / 379,728 |

Early routing success could coexist with poor predictions. At window 4,569 Hidden switched back to slot 0 after an error. On the next window it got only 5/16 letters correct. At window 9,487 it made the same switch and immediately got 16/16 on the second window. In every post-recruitment change the queue was either empty or held two examples before the first prediction. A single outcome could change the route but could not complete an optimizer batch.

Across all 57,000 windows after 6k Hidden made exactly 11 comparisons and 11 revisions, all at real changes. Visible made none. Neither made any harmful revision. Outside the first pair of each visit both runs got 83,200/83,200 paired R cells, 176,622/176,624 N cells and 175,648/175,648 S cells. Both passed the planned live criteria.

## Held-out tests with learning frozen

Each checkpoint starts with its saved choices. Within each delay the test cycles through R, S, N four times, in blocks of 20, 40, 28 and 40 pairs per rule. Every example is used once. Each pair swaps the two cues. A cell gets joint credit only if all six answers across the three rules are right. The main score includes all 12,288 paired cells. The interior score drops the first pair at corresponding positions in each block, leaving 11,904. The two longest delays have 48 and 64 distracting frames, beyond the 32 seen in training.

| Windows seen | Visible % | Hidden % | Hidden interior % | Hidden 48 frames % | Hidden 64 frames % |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 500 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 3,000 | 1.807 | 1.766 | 1.823 | 1.074 | 1.074 |
| 6,000 | 99.919 | 96.688 | 99.807 | 96.777 | 96.777 |
| 12,000 | 99.984 | 96.867 | 99.992 | 96.875 | 96.875 |
| 24,000 | 100.000 | 96.875 | 100.000 | 96.875 | 96.875 |
| 36,000 | 100.000 | 96.875 | 100.000 | 96.875 | 96.875 |
| 48,000 | 100.000 | 96.875 | 100.000 | 96.875 | 96.875 |
| 63,000 | 100.000 | 96.875 | 100.000 | 96.875 | 96.875 |

Both runs first passed 95% overall and 90% on both unseen delays at 6k. Neither regressed below the threshold. From 24k onward Hidden missed exactly the first window of each of 24 R blocks and 24 N blocks. These errors occurred at the same paired positions across the two rules. This cost 24 × 16 = 384 joint cells. All 11,904 remaining cells passed. The resulting 96.875% depends on how often the rule changes.

**Fixed opening control.** On the same saved weights, always taking the spare on an opening match gave 0% joint in Hidden at every checkpoint. Identical inputs received the same prediction under opposite rules. At 63k this control scored 0% on R and 100% each on N and S. With separate openings the fixed and feedback choices agreed on the open tests. All Visible model weights and starting states at the nine checkpoints matched the previous zero-start learner.

**Earlier tasks.** The 3,328 earlier A/D/O/Discs histories kept every scored pixel at every checkpoint in both conditions and controls. A stayed at 88.56%, D at 88.27%, joint conflicting cells at 86.10%, first-page recall at 99.56% and Discs food detection at 47.07%. R is now a switching task. At the final checkpoint Hidden changed 24 of its 1,536 open R forecasts. The original frozen path still produced exactly its previous images.

## Limits and verification

This is one seed with two cleanly opposed answers and prompt, reliable feedback. The predictor already knew R and had two spare readouts. The experiment tests competition between the frozen predictor and one learned alternative per key. It does not test many conflicting rules per opening, noisy outcomes, automatic removal of stale keys or a changing backbone. A route error after an unpredictable change is a cost of missing information. The result gives no guarantee of a single-error recovery under noise.

Independent checks decoded the live forecasts and all 36 held-out archives, replayed choices and assignments, and checked active state, protected weights and optimizer clocks. CPU reconstruction of 94 pre-update forecasts from saved prefixes differed by at most one grayscale level from the GPU. The video shows 159 distinct windows across all 42 visits, with the outcome revealed separately on each of 15 R/N changes. Only open tests were used. The closed exam stayed unopened.

[Data](../dev/hidden_data.py) · [Controller](../dev/hidden_model.py) · [Training](../dev/hidden_train.py) · [Evaluation](../dev/hidden_eval.py) · [Live scores](../dev/hidden_live.py) · [Held-out scores](../dev/hidden_scores.py) · [Audit](../dev/hidden_audit.py) · [Checks](../dev/hidden_checks.py) · [Media](../dev/hidden_media.py)

Use the project Python environments, RTX 3090 and archived vm-00222, vm-00263, vm-00266 and vm-00270 outputs. Allow 18 GiB for temporary features and 1.5 GiB for results. Run from this directory.

```sh
export OUT="$(mktemp -d)"
export CACHE="$OUT/features"
make test run
```

A clean export of `exp/vm-00271` passed 28 tests. The cached inputs, every model and optimizer checkpoint, training traces, 36 forecast archives, scores, routing statistics, live forecasts, chart and video reproduced byte for byte. The CPU audit also passed.

## Next

Test whether an isolated misleading outcome makes the predictor switch unnecessarily. Keep the hidden rules and inject occasional contradictory outcomes during otherwise stable visits. Compare a single surprise with requiring two consecutive wins by the challenger. Count false switches, time to recover from real changes and mistakes assigned to the wrong branch.
