# vm-00192 · Choosing between a frozen model and ordinary learning

**Complete, pending tag · 2026-12-17.** Source pending · [Task 00206](../tasks/00206-switch-gate.md) · [Makefile](Makefile) · [Selector](../dev/gate.py) · [Scoring](../dev/switch_gate_eval.py)

**The selector kept the original forecast accuracy and matched ordinary learning on the new world in both orders.** Across 40,960 choices it picked the frozen checkpoint on all 20,480 old-world starts and the ordinary continuation on all 20,480 new-world starts. There were no ties. This held on both seeds at all five checkpoints. The same recording starts recur across models and ages.

The largest change was on **new Breakout balls**. Removing fast-weight decay raised accuracy from 10.20% to 63.95% while old food accuracy stayed at 34.23%. In the opposite order, old ball accuracy stayed at 84.90%. New food accuracy rose from 4.15% to 7.25%, but the size of that advantage over decay was uncertain across seeds.

## Results after 20k ticks in the new world

All numbers are percentages. The first four score columns show position accuracy 16 frames ahead. **Gate** is the new selector without decay. **Ordinary use** is the percentage of starts for which it picked the ordinary continuation.

| First world | Target | Frozen | Ordinary | Decay gate | Gate | Ordinary use |
| --- | --- | --- | --- | --- | --- | --- |
| Breakout | Old ball | 84.90 | 0.00 | 84.90 | 84.90 | 0.00 |
| Breakout | New food | 0.00 | 7.25 | 4.15 | 7.25 | 100.00 |
| Discs | Old food | 34.23 | 0.00 | 34.23 | 34.23 | 0.00 |
| Discs | New ball | 0.00 | 63.95 | 10.20 | 63.95 | 100.00 |

## What the selector knows

We paired each of the four 120k-tick switch models from [vm-00190](../00190-fast-consolidation/README.md) with its ordinary continuation. One watched Breakout and then moving discs. The other order reversed those worlds. Each order used two training seeds. The continuation learned for 20k ticks from the newest window and seven replay draws, all from the second world. Both models were fixed for evaluation. This study required no new training.

- **Frozen** keeps the original switch weights S.
- **Ordinary** uses the same model after further AdamW training. The accumulated difference from S plays the role of fast weights. There is no explicit decay or transfer into the frozen copy.
- **Gate** selects Frozen or Ordinary. It needs two sets of weights, both available at prediction time.
- **Decay gate** uses the [previous selector](../00191-gate/README.md) with the same Frozen model. Its other predictor has fast changes that decay with a 1,000-update half-life. This provides a direct comparison at the same ages.

At each forecast start s, each candidate predicts frames s−7 through s from the preceding 24 frames. The [selector](../dev/gate.py) compares their squared pixel errors on those eight already observed frames. It chooses the smaller error, with ties going to Ordinary. No world label, positions, reward or frames after s enter that decision.

The chosen model uses the latest 24 images through s and predicts the next 100 frames in blocks of eight, continuing on its own predicted codes. The choice stays fixed throughout the forecast. From scratch this takes two eight-frame predictions before the chosen rollout. We saved the choices first, then selected the entire matching set of archived readings for each start, including all objects and horizons.

## How to read the comparison

The primary result uses **20k ticks after the switch, 16 frames ahead**. A hit requires a detection within two pixels. Missing detections count as misses. We used four open recordings per world, 1001 and 3001–3003, with 256 starts each. Recording 2001 stayed closed. At +16 a seed has 2,048 food targets or 1,010 fully visible active balls across all four recordings. Recordings and training seeds carry equal weight. The Ordinary share counts every start, including those without an eligible ball.

As in the previous test, a lead requires at least three percentage points on both training seeds in at least three of the same four recordings. A deficit uses the reverse rule. Unresolved differences cannot establish equivalence. [Task 00206](../tasks/00206-switch-gate.md) specified two decisions for each order.

- **Uses both skills** requires a lead over Ordinary on the old task and Frozen on the new one, without a measured deficit against Frozen on the old task or Ordinary on the new one.
- **Improves on decay** requires a lead over the Decay gate on the new task without a measured deficit on the old task.

| First world | Uses both skills | Improves on decay |
| --- | --- | --- |
| Breakout | Pass | No |
| Discs | Pass | Pass |

The accuracy tables show percentages for each training seed. Paired differences are percentage points at 20k. We also applied the same decision rule to the average across the five matched saves. Stable counts how many of the five leave-one-save-out comparisons preserved that average decision.

## Breakout first, then Discs

Gate located 1,715 of 2,020 old balls and 297 of 4,096 new food targets within two pixels at +16. The frozen model alone located zero new food targets. The new food lead over Frozen cleared the rule at 20k, but the five-save comparison became unresolved when omitting either 15k or 20k. The alternate centre reader also showed a lead over Frozen at 20k, but its five-save comparison was unresolved. The gains on this task came late.

Against the Decay gate, new food improved in all eight seed and recording pairs. The gains averaged 3.76 and 2.44 points for the two seeds. No recording reached three points on both seeds. At +8, the endpoint did show a lead over the Decay gate. The five-save +8 lead survived two of five omissions. Old ball predictions used the identical frozen model throughout.

![Breakout first. Gate follows Frozen on old balls and Ordinary on new food at every age.](images/court_first.png)

### Accuracy at +16 by training seed

| Target | Seed | 2k | 5k | 10k | 15k | 20k | Ordinary use at 20k |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Old ball | 1 | 81.68 | 81.68 | 81.68 | 81.68 | 81.68 | 0.00 |
| Old ball | 2 | 88.11 | 88.11 | 88.11 | 88.11 | 88.11 | 0.00 |
| New food | 1 | 1.03 | 1.03 | 3.56 | 5.66 | 7.42 | 100.00 |
| New food | 2 | 0.78 | 1.27 | 2.78 | 4.64 | 7.08 | 100.00 |

### Gate minus each reference at +16

| Target | Reference | Seed 1 | Seed 2 | 20k | Five saves | Stable |
| --- | --- | --- | --- | --- | --- | --- |
| Old ball | Frozen | +0.00 | +0.00 | unresolved | unresolved | 5/5 |
| Old ball | Ordinary | +81.68 | +88.11 | ahead | ahead | 5/5 |
| Old ball | Decay | +0.00 | +0.00 | unresolved | unresolved | 5/5 |
| New food | Frozen | +7.42 | +7.08 | ahead | ahead | 3/5 |
| New food | Ordinary | +0.00 | +0.00 | unresolved | unresolved | 5/5 |
| New food | Decay | +3.76 | +2.44 | unresolved | unresolved | 5/5 |

## Discs first, then Breakout

Gate located 1,402 of 4,096 old food targets and 1,292 of 2,020 new balls at +16. Ordinary alone located no old food targets. On the new ball task the Decay gate scored 10.20% while Gate reached 63.95%. The improvement was 52.86 and 54.64 percentage points on the two seeds. It also cleared the rule at +8 and +32. The five-save advantage survived all five omissions at each of those three horizons.

The two selectors picked their respective continuation on every new-world start. The improved ball score therefore came from the stronger continuation. Both selectors retained the same old food score at every save.

![Discs first. Both selectors retained food accuracy. Ordinary learning improved new ball forecasts.](images/discs_first.png)

### Accuracy at +16 by training seed

| Target | Seed | 2k | 5k | 10k | 15k | 20k | Ordinary use at 20k |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Old food | 1 | 34.08 | 34.08 | 34.08 | 34.08 | 34.08 | 0.00 |
| Old food | 2 | 34.38 | 34.38 | 34.38 | 34.38 | 34.38 | 0.00 |
| New ball | 1 | 3.76 | 16.23 | 45.44 | 52.97 | 63.65 | 100.00 |
| New ball | 2 | 3.56 | 23.37 | 50.10 | 52.87 | 64.25 | 100.00 |

### Gate minus each reference at +16

| Target | Reference | Seed 1 | Seed 2 | 20k | Five saves | Stable |
| --- | --- | --- | --- | --- | --- | --- |
| Old food | Frozen | +0.00 | +0.00 | unresolved | unresolved | 5/5 |
| Old food | Ordinary | +34.08 | +34.38 | ahead | ahead | 5/5 |
| Old food | Decay | +0.00 | +0.00 | unresolved | unresolved | 5/5 |
| New ball | Frozen | +63.65 | +64.25 | ahead | ahead | 5/5 |
| New ball | Ordinary | +0.00 | +0.00 | unresolved | unresolved | 5/5 |
| New ball | Decay | +52.86 | +54.64 | ahead | ahead | 5/5 |

## Forecasts through 100 frames

The five horizon columns give Gate's endpoint accuracy in percent. The remaining columns use +16. Centre uses the alternate food detector. Missing gives the share without a detection. Other is accuracy for the paddle or poison. Whole-frame RMSE uses grey levels from 0 to 255.

| First world | Target | +8 | +16 | +32 | +64 | +100 | Centre | Missing | Other | Other missing | RMSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Breakout | Old ball | 93.13 | 84.90 | 54.34 | 19.51 | 7.66 | — | 6.44 | 96.58 | 0.93 | 7.41 |
| Breakout | New food | 36.11 | 7.25 | 1.10 | 0.44 | 0.20 | 6.91 | 26.12 | 14.01 | 14.33 | 28.28 |
| Discs | Old food | 75.98 | 34.23 | 5.62 | 0.66 | 0.66 | 34.72 | 3.27 | 53.59 | 2.00 | 21.30 |
| Discs | New ball | 82.05 | 63.95 | 33.29 | 11.74 | 4.95 | — | 11.64 | 95.46 | 1.37 | 8.67 |

## What this establishes

The two-model system can recover the original forecast by selecting a stored checkpoint. Ordinary training by itself still lost the old skill. The experimenter chose when to save the first model. At inference the selector required only observed pixels. We did not test when to create a new checkpoint or how to keep memory use bounded as more worlds arrive.

Breakout and Discs look very different. Every history in this test belongs to one world. A selector can succeed by recognizing visual differences even if it cannot distinguish two sets of dynamics with similar images. Two seeds and separate open recordings make this an exploratory result.

## Next

Test a continuous stream with unannounced switches in both directions. Keep the selector fixed, allow a history to span a change, and measure how long it takes to pick the appropriate model, how often it switches unnecessarily and how quickly prediction accuracy recovers. A second test with similar visuals and different dynamics could separate scene recognition from sensitivity to motion.

## Checks

Both source archives passed their SHA-256 manifest checks. The four CPU workers completed the choice stage in 1 minute 49 seconds including the manifest checks. The frozen predictor's past errors matched the previous experiment exactly. Reconstructing the Decay gate from the original per-start readings also reproduced its archived scores.

The [independent check](../dev/switch_gate_check.py) recomputed decisions from 160 records per selector, verified the original experiment's 672 score records, and matched 54 paired comparisons, their endpoints, 270 omissions and both decision rules. The comparison itself used 352 distinct original records for the switch, ordinary and decay predictors. The remaining records cover other views of the earlier experiment.

The [direct replay](../dev/gate_replay.py) repeated inference on four of the 160 new records, covering both world orders, both training seeds and all four open recording seeds. All 1,024 starts matched the archived past errors, choices, detections and pixel error readings. The remaining 156 records were recounted without repeating inference.

## Reproduction

Use the project CPU environment and a fresh absolute `OUT`. The [Makefile](Makefile) uses `~/data/research/visual-motor-agent` as the data root by default. `PREVIOUS` points to `exp_00190` for checkpoints, metadata and forecast readings. `GATED` points to `exp_00191` for the earlier choices and summary. `MIXED` supplies recording and target checks from `exp_00170`. The `inputs` target checks the two prior archives against their original SHA-256 manifests.

Run from `visual-motor-agent/00192-switch-gate` with these archives in place.

```sh
export OUT="$HOME/data/research/visual-motor-agent/recheck_00192"
make test
make inputs
make -j4 choices
make tables
make check
make replay
make media
```

The `--ordinary` option on the selector and replay scripts selects this experiment. In the saved records, `slow_sq` holds the Frozen errors, `combined_sq` the Ordinary errors and `fast` marks starts that chose Ordinary. The [scorer](../dev/switch_gate_eval.py) writes `worlds.npz`, `decisions.json` and `tables.md`. Full records and source snapshots are under `~/data/research/visual-motor-agent/exp_00192/`.

The [media script](../dev/switch_gate_media.py) shows both training seeds at 20k on four starts from recording 3001. The movies in `videos/` are `court_first_court.mp4`, `court_first_discs.mp4`, `discs_first_discs.mp4` and `discs_first_court.mp4`. The first word gives the world learned first, and the last gives the world shown.
