# Which changes helped in both worlds?

We score how often a model that watches grey images can locate a food disc or a ball within two pixels. Most comparisons train separate models on the same budget in the two worlds. Three experiments train one model on both, either alternating the worlds or switching once.

## What I would keep

**A 4 × 4 grid, eight frames per pass and joint training from the start.** The reference encoder turns four 64 × 64 grey images into 16 tokens of 64 values each. One transformer reads the latest six grids and predicts two more in one call. The decoder turns each grid back into four images. To keep going, the model appends its predicted grids and calls the same transformer again.

**Masking helped at 60k ticks.** Hiding each observed token independently with probability 1/16 during training improved clean accuracy at both +8 and +16 in both worlds. At +16 the share of food discs located within two pixels rose from 19.9% to 24.6%. For the ball it rose from 56.0% to 72.1%. The gains survived every checkpoint omission. At the 60k endpoint alone the ball gap was smaller, 72.9% to 79.9%. The [240k comparison](../00180-long-mask/README.md) left both +16 differences unresolved. At +32 a ball advantage depended on one checkpoint. At +100 the masked model still located only 0.4% of food discs and 6.0% of balls.

**Four passes helped in different ways.** On Discs the transformer improved its own first draft and finished level with an independently trained one-pass model. On Breakout the four-pass model led at +16, 70.5% to 56.0%. Using only the first pass on each eight-frame block reached 70.8%. This makes the training procedure worth investigating before spending more inference time.

**When observations stop, keep forecasting.** At +16, training on two predicted blocks did not reliably beat ordinary one-block training in either world. During a gap, the one-block model still rolls forward on its own predictions. With 32 frames missing it located 39.8% of balls at +40. The recurrent model given explicit missing inputs located 1.1% of balls and 71.1% of paddles. The two models also differ in architecture and training.

**The transformer used a second input.** A small encoder supplied planned camera movements to the same transformer. On identical histories followed by opposing commands the forecast favored the correct view on both worlds. With ordinary camera motion the +8 paddle score was 92.2%, but the model only placed 2.6% of balls correctly. The translated walls can identify the camera path on their own. On Discs the input raised +8 food accuracy from 8.4% to 38.9%. At long horizons nearly white disc forecasts fooled the position reader on one seed. [The wrong-scene check](../00169-camera-input/README.md#why-the-long-range-score-rises) shows why we also inspect images and pixel errors.

## One model trained on both worlds

In [vm-00170](../00170-two-worlds/README.md) each world supplied 120k ticks. At the final checkpoint the alternating model located **84.0% of balls and 28.1% of food discs** at +16, compared with 86.4% and 33.1% from the two separate models. The cost of sharing remained unresolved across the two seeds. Training entirely on Breakout and then entirely on Discs erased the ball score at +16 by the first check after the switch. That study tested only this order and used no replay from the first world.

[Masking in an alternating model](../00186-shared-mask/README.md) left the +16 differences unresolved. [After a switch](../00187-rehearsal/README.md), zero first-world replay left nearly zero +16 accuracy in either order. With 10% of replay slots from the first world, the original food score averaged 23.42% against 34.23% before the switch. The original ball score averaged just 7.34% against 84.90% before. When both streams remain available, I would keep alternating.

## How to read the comparisons

The original series, vm-00161 through vm-00179, has nine pairs and one shared two-world experiment, 80 training runs and 6,960,000 ticks. The same two seed numbers use the same respective GPUs throughout. Reused references, early exits and control readings add no training runs.

The models observe images alone except when the camera experiment also supplies the movement plan. A script plays Breakout. No model chooses actions. At +16 the targets span two blocks for the reference model. The two plots below use the same scale.

![Comparison of food and ball position accuracy 16 ticks ahead](../00179-court-camera/images/worlds.png)

## Changes in position accuracy

Numbers are **percentage points** relative to the named reference. Positive values favor the first method. Each column averages two training seeds, four exam recordings and the six comparison checkpoints for each experiment. Bold values cleared the planned threshold in either direction, at least three points on both seeds in the same three or more exams. A dagger (†) means at least one of the six checks that left out a checkpoint changed the decision. Plain numbers are unresolved.

| Question and reports | Method minus reference | Food +8 | Ball +8 | Food +16 | Ball +16 |
|---|---|---:|---:|---:|---:|
| Length · [Discs](../00161-forecast-length/README.md) / [Court](../00171-court-length/README.md) | Four minus Eight | +1.23 | +1.72 | +1.04 | -2.31 |
|  | Sixteen minus Eight | -9.62 | **-45.11** | -9.60 | **-47.51** |
| Refinement · [Discs](../00162-iterative-refinement/README.md) / [Court](../00172-court-refinement/README.md) | Two minus Eight | -1.90 | +2.29 | -1.12 | +2.27 |
|  | Quad minus Eight | +0.03 | **+12.68** | +0.06 | **+14.50** |
|  | Quad minus QuadFirst | **+22.03** | +0.41 | **+12.98** | -0.35 |
| Second decoder · [Discs](../00163-second-decoder/README.md) / [Court](../00173-court-decoder/README.md) | Change minus Eight | -0.03 | +5.56 | -0.37 | +7.52 |
|  | Repeat minus Eight | +1.01 | -21.78 | +0.67 | -20.17† |
|  | Change minus Repeat | -1.04 | +27.34 | -1.04 | +27.69 |
| Pretraining · [Discs](../00164-pretrain/README.md) / [Court](../00174-court-pretrain/README.md) | Adapt minus Eight | +0.11 | -31.06 | -0.57 | -22.19 |
|  | Freeze minus Eight | **-17.52** | **-72.86** | **-8.74**† | **-55.96** |
|  | Adapt minus Freeze | **+17.63** | +41.80 | +8.17 | +33.77 |
| Feedback · [Discs](../00165-progressive/README.md) / [Court](../00175-court-feedback/README.md) | Ramp minus Single | -0.87 | +0.90 | -0.74 | +3.14 |
|  | Always minus Single | **-11.02** | **-5.27** | **-9.08**† | -3.64† |
|  | Ramp minus Always | **+10.15** | **+6.17** | **+8.34**† | +6.77† |
| Grid · [Discs](../00166-spatial-compression/README.md) / [Court](../00176-court-grid/README.md) | Coarse minus Eight | **-42.72** | **-44.77** | **-17.68** | **-36.94** |
|  | Fine minus Eight | -4.85 | +3.16 | -3.15 | -1.55 |
| Inputs · [Discs](../00167-input-regularization/README.md) / [Court](../00177-court-regularization/README.md) | Mask minus Eight | **+5.24** | **+12.05** | **+4.72** | **+16.06** |
|  | Jitter minus Eight | +0.71 | -21.18 | +0.14 | -14.48 |
| Memory · [Discs](../00168-persistent-tokens/README.md) / [Court](../00178-court-memory/README.md) | Carry minus Single | -1.28 | **-10.57**† | -2.12 | -9.45† |
|  | Recent minus Single | -1.98 | **-14.75** | -2.35 | **-16.51** |
|  | Carry minus Recent | +0.70 | +4.19 | +0.23 | +7.06 |
| Camera · [Discs](../00169-camera-input/README.md) / [Court](../00179-court-camera/README.md) | Given minus Silent | **+30.53** | +2.62 | +7.43† | +0.77 |
|  | Given minus Hidden | **+28.41** | +2.60 | +7.72† | +0.77 |

Eight predicts eight frames per pass from 24 observed frames. It trains for 60k world ticks. Single uses the same approach with checkpoints through 120k ticks. Both feed back their own predicted grids during evaluation. Each trained model receives the same number of world ticks as its reference. Training and inference costs vary.

Quad trains the same transformer to predict an eight-frame block in four passes. QuadFirst uses those weights and stops after one pass on each block. The comparison with Eight changes the training as well. The comparison with QuadFirst isolates the extra calls at inference.

The memory rows show ordinary forecasts with no gap. The [separate memory test](../00178-court-memory/README.md#comparing-the-worlds) asks what remains eight ticks after 32 missing frames. Its primary comparison uses Recent as the reference.

For the camera comparison, Given can read planned movements. Silent sees only the translated images. Both train for 120k ticks. Hidden uses Given’s weights with movement commands withheld. Their scores come from moving views.

## The same architecture on different scenes

The baseline predicts a 64 × 64 grey image at each tick. The horizons below count from the last observation. A missing detection counts as a miss. We evaluate two food discs at every start and only whole, active balls. The paddle is tracked separately. The objects and backgrounds differ, so compare each change with its own reference in the table above.

| Position within two pixels, 35k–60k (%) | +8 | +16 | +32 | +64 | +100 |
|---|---:|---:|---:|---:|---:|
| [Food discs](../00161-forecast-length/README.md) | 60.3 | 19.9 | 2.5 | 0.4 | 0.3 |
| [Ball](../00171-court-length/README.md) | 72.9 | 56.0 | 27.5 | 7.5 | 3.2 |
| [Paddle](../00171-court-length/README.md) | 98.2 | 94.2 | 75.3 | 38.2 | 21.2 |

For a visual comparison, open `~/data/research/visual-motor-agent/exp_00171/videos/eight_worlds.mp4`. Each row shows the real scene and both training seeds at 60k. Outlines mark true locations. The examples come from recording 3001 and the two worlds use different scenes.

The reports include the secondary comparisons, per-seed checks, model settings and reproduction commands. These are exploratory results from two training seeds. The final exam remains closed.

Rebuild the chart with [court_overview.py](../dev/court_overview.py) using the [archived scores](../00179-court-camera/README.md#reproduction).

## Ten follow-ups, vm-00180 through vm-00189

These studies used 70 new training jobs and 8,640,000 ticks. Two used frozen checkpoints only. In the switch study each first-world run counts once even though four continuations used its weights. The studies used two training seeds and four open recordings per world. The held-out exam remains closed. Different budgets and forecasting horizons make direct rankings across rows misleading.

| Question | Reading |
|---|---|
| [Masking at 240k](../00180-long-mask/README.md) | At +32, ball accuracy rose from 66.8% to 72.7%. Omitting 160k removed the lead. |
| [Four passes](../00181-mask-refine/README.md) | At +32 the first draft located 73.8% of balls and the fourth 73.3%. Training took about 2.7 times as long as for one pass. |
| [Cutting observations short](../00182-drift/README.md) | Losing eight observations cost 42.3 points on food and 12.8 on balls with the same target. |
| [Consistency loss](../00183-consistency/README.md) | The two seeds disagreed about the direction of the +32 change in each world. |
| [Slower guidance](../00184-dual-rate/README.md) | Better +32 ball accuracy than Eight. The difference from the matched two-transformer control was unresolved. |
| [Recurrent state](../00185-memory-roll/README.md) | At +40 keeping the state gave 30.4% ball accuracy, clearing it 0.7%. The reset also impaired short forecasts. |
| [Masking across worlds](../00186-shared-mask/README.md) | At +16 one seed gained 10.82 points on food, the other 0.57. Both worlds remained unresolved. |
| [Replaying old windows](../00187-rehearsal/README.md) | The smallest rate to help at +16 without a measured deficit on the new world was 1% for Discs first and 10% for Breakout first. |
| [Older history](../00188-history/README.md) | At +32 the ball score rose from 16.4% to 31.6% against the matched control. The comparison with ordinary Eight was unresolved. |
| [Three futures](../00189-futures/README.md) | More diverse predictions improved the +8 distribution score. Choosing one branch gave no clear +32 position gain. |

I would keep the eight-frame single-pass model as the starting point. When evaluating replay, report old and new accuracy separately. The paddle score can remain high even when the ball has all but disappeared.

## Fixed targets with earlier observation cutoffs

[vm-00182](../00182-drift/README.md) reused Eight and Mask at 60k in both worlds. Ending observation eight ticks earlier while keeping the target fixed cost Mask 42.3 percentage points on food and 12.8 on the ball. We could not resolve whether training with masking reduced the first drop. This test changes both the information available and the number of predictions fed back.

Run `make -j2 score` in that directory with the original archives in `DATA`. The two `drift_forecast.py` jobs retain the endpoint images. Use `make check report media` to compare them against the project reader, recount all 32 original gap-zero records and generate the tables and movie. The largest gap shows 32 predicted frames, with the 24 real observations preceding the displayed interval. These are single-checkpoint scores.

## Recurrent state and prediction through a gap

[vm-00185](../00185-memory-roll/README.md) compares four inference conditions on the same Carry checkpoints. Use `make -j4 score`, then `make tables check media`, with the original vm-00168 and vm-00178 runs in `DATA`. Use eight CPU threads as in the Makefile to reproduce the archived rounded forecasts. The `memory_roll.py` probe clears the recurrent state once at the gap onset, preserving the recent grids. Predictions and flagged missing inputs both update the recurrent state throughout the gap.

Keeping the state while predicting reached 30.4% ball accuracy at +40, versus 0.7% after a reset. Feeding flagged missing inputs with the state intact reached 1.1%. The +40 food comparison was unresolved. The large effect of resetting even at +8 leaves open how much the state actually preserves from before the latest 24 observations.

## Long training with and without masking

[vm-00180](../00180-long-mask/README.md) repeats the one-pass comparison for 240k ticks. Across six late saves, masking raised +32 ball accuracy from 66.8% to 72.7%. Omitting 160k leaves the comparison unresolved. At +16 neither world cleared the rule. At +100 the final disc images still varied, but their pixel errors favored the correct scene only about half the time.

Use [rollout.mk](../dev/rollout.mk) with per-experiment settings and a fresh absolute `OUT`. The Makefile runs on the 3090 for seed 1 and the 4090 for seed 2. The `score` jobs use six CPU threads each. `FOLLOW=1` lets them wait for complete checkpoints. Run `make tables check media` in order. [rollout_report.py](../dev/rollout_report.py) validates inputs, initialization, score records and paired decisions including omissions. [rollout_display.py](../dev/rollout_display.py) makes the cross-world chart and compact tables. The vertical scales differ. [rollout_course.py](../dev/rollout_course.py) groups eligible balls into straight flights, turns and paths containing a pause. [rollout_sanity.py](../dev/rollout_sanity.py) reruns the final checkpoints, stores +32 and +100 images and compares them with a different scene in the same recording. Use `--check` to recount without the models. Distinct outputs can still lose track of which scene they belong to.

## Four passes with and without masking

[vm-00181](../00181-mask-refine/README.md) compares the first and fourth drafts on the same four-pass checkpoints. At +32 QuadFirst placed 73.8% of balls versus 66.8% for Eight, a lead that survived every omission. Quad reached 73.3%. On Discs at +16, running all four passes raised food accuracy from 33.9% to 39.0%, about level with Eight. We could not establish a gain from combining masks and four passes. At the closest scored training times, 80k on four passes fell short of 240k on one pass.

[mask_refine.py](../dev/mask_refine.py) draws the training mask once per batch and keeps it across drafts. `--passes 1` on the scorer stops at the first draft of every block. Use the 180 scores as controls from `DATA`. The report prints the change in the masking effect with four passes, with numeric offsets converted to strings before rendering. A training reconstruction error and the error from holding a repainted frame still against a later target measure different things.

## Consistency between two forecast paths

[vm-00183](../00183-consistency/README.md) tests [consistency_wm.py](../dev/consistency_wm.py) with `--two_blocks 1` and `--consistency 0` or `0.5`. The same model computes the reference from real intermediate frames without gradients. In both variants, gradients through the first predicted block carry information from the second. The additional penalty gave unresolved +16 and +32 comparisons in both worlds. The two arms have matching replay hashes. At +32 the centre reader could not measure the food area in nine of Feed’s 48 late records. A missing area average does not remove any position attempts. Even when all first blocks vary, food may disappear later in the forecast. Use [rollout_probe.py](../dev/rollout_probe.py) with a single scored checkpoint for a separate diagnostic. At 25k Feed seed 2 produced bright disc forecasts at +100 and scored 15.53% on food, below the 16.85% from swapping scenes.

## Fast and slow transformers

[vm-00184](../00184-dual-rate/README.md) tests [dual_rate_wm.py](../dev/dual_rate_wm.py) with `--dual guide` or `parallel`, `--window 28 --block 4` and 40-frame training examples. The slow branch drafts 16 frames. The fast branch advances four frames at a time. Guide uses each draft grid at its matching step. At +32 ball accuracy was 42.85% for Guide versus 27.49% for Eight and 33.95% for Parallel. Guide led Eight at +16 and +32. Only one recording supported the +32 difference against the matched control. No +32 lead on Discs. These are different rates of forecasting, with both branches updated together.

The default score archives for Eight are vm-00161 and vm-00171. Recompute their rounded forecasts with the original eight CPU threads, and those from the current series with six. The endpoint check in `rollout_sanity.py` switches automatically for studies 184 and 188. Compare historical training time cautiously because other jobs shared the cards.

## Compression of older observations

[vm-00188](../00188-history/README.md) uses [history_wm.py](../dev/history_wm.py) with `--window 72 --block 8 --clip 4 --history pooled` or `recent`. The two summary positions hold five-grid averages or zeros. Both models still store 16 grids and recompute the summaries on every block. Give both 64 frames at inference even though the movie shows the latest 24. At +32 on the court, Pooled beat RecentOnly 31.60% to 16.43% and led on both seeds. The latter located just 0.76% of balls on seed 2. The comparison with ordinary Eight stayed unresolved in both worlds. Keep whole-frame checks separate from tracking a small ball.

## Several possible futures

[vm-00189](../00189-futures/README.md) trains [futures_wm.py](../dev/futures_wm.py) with `--objective average` or `winner`. Both route to the most probable branch on each eight-frame step. Passing a random generator samples the next branch instead. Run `make distribution distribution-check` in order after the main scores. [futures_eval.py](../dev/futures_eval.py) saves the +8 candidate images and branch logits, measures exact expected distances, energy and coverage, and generates `videos/futures.mp4`. The distribution score improved on both worlds with all six omissions. The change came mostly from greater diversity. Only the top choice can be used as the model’s deterministic forecast. Hindsight coverage is an upper bound per target. At +32 neither world had a resolved difference.

## Masking in a shared model

[vm-00186](../00186-shared-mask/README.md) uses [rehearsal.py](../dev/rehearsal.py) with `--arm Shared`, alternating the court and discs with independent replay histories. It compares 240k alternating ticks with Mixed from vm-00170 and the first 120k ticks per world of Mask from vm-00180. Use [rehearsal_eval.py](../dev/rehearsal_eval.py) with `shared`. At +16 the changes from masking were +10.82 and +0.57 points for food, +4.52 and +0.40 for the ball. The gain came mainly from one seed. The comparison with separate Mask models also remained unresolved at +16. Omitting the last save produced a +32 ball deficit against Mask.

## Replaying an earlier world after a switch

[vm-00187](../00187-rehearsal/README.md) runs [rehearsal.py](../dev/rehearsal.py) with Court or Discs for the first 120k ticks, then restores weights, optimizers and random states for each 120k continuation. Rate suffixes 0, 1, 5 and 10 specify the percentage of seven replay slots taken from the first world. Every step with a complete window includes the latest real example. The 0% condition still samples seven current-world windows. Use [rehearsal_eval.py](../dev/rehearsal_eval.py) with `rehearsal` and [rehearsal_check.py](../dev/rehearsal_check.py) to verify the branch point and paired comparisons.

The smallest rate to improve first-world accuracy at +16 without a measured second-world deficit was 1% for Discs first and 10% for Breakout first. Both decisions survived all six omissions. At 10% the ball score after switching to Discs reached just 7.34% versus 84.90% before. The same replay fraction in the other direction hurt new ball forecasts at +32, and at +16 when omitting either of the last two saves. No tested rate restored the pre-switch score at +16 in either order.

## Fast and slow weights after a switch

[vm-00190](../00190-fast-consolidation/README.md) starts [consolidation.py](../dev/consolidation.py) from the four vm-00187 switch files. Use `--first Court` or `--first Discs` with `--arm Ordinary`, `Decay` or `Constant` and `--seed 1` or `2`. Each run learns from 20k new ticks with seven current-world replay slots. The split methods decay the fast component with a 1,000-update half-life. Constant moves 0.0001 of the decayed component into the slow weights before applying the new AdamW displacement. The identical transfer must be subtracted from the fast component. The combined weights change through subsequent decay. Only `training.pt` saves the full state for a continuation.

Use [consolidation_eval.py](../dev/consolidation_eval.py) with `Before` for the switch model and `Slow` for the slow component of Constant. The [Makefile](../00190-fast-consolidation/Makefile) supports `FOLLOW=1` for CPU scoring alongside training, `tables` for checkpoint and paired results, `check` for the training and score audits and `media` for per-seed plots and matched videos. The 20k endpoint determines whether to extend. The mean of five saves can obscure rapid forgetting.

At +16 the slow component of Constant located 82.72% of old balls at 2k while the combined model located none. By 15k the slow component also scored zero. In the other order old food fell to 0.10% under Decay and 0.07% under Constant at 20k. Both impaired learning the new ball task. Keep the frozen slow model as a reference for testing whether recent errors can select which weights to use. A slow-only result cannot establish retention by the combined predictor.

## Choosing when to use fast weights

[vm-00191](../00191-gate/README.md) uses [gate.py](../dev/gate.py) to compare predictors using observed pixels. At each start s, predict s−7 through s from s−31 through s−8 with Slow and Combined. Compare the two summed squared errors, breaking ties toward Combined. The chosen predictor uses real history through s and generates the next 100 frames. The [Makefile](../00191-gate/Makefile) runs `make -j4 choices` on CPU. `PREVIOUS` is the vm-00190 archive and `MIXED` supplies open recording checks from vm-00170. Use `make tables` after all choices finish. [gate_eval.py](../dev/gate_eval.py) selects complete archived readings by start. `make check` recounts every decision and score. [gate_replay.py](../dev/gate_replay.py) regenerates a sample with the original batch sizes. `make media` shows each choice after its observed frames.

Frozen slow weights returned the original +16 scores of 84.90% on balls and 34.23% on food. The gate chose the combined predictor on every new start. New ball accuracy was still only 10.20% versus 63.95% with Ordinary. With constant transfer, both predictors lost most of the first skill. On new balls the selector could also hurt, reaching 23.41% against 29.45% with Combined. Each exam history belongs to one visually distinct world. These results leave open how quickly the selection can react inside a changing stream.

## Frozen model and ordinary learning

[vm-00192](../00192-switch-gate/README.md) uses `--ordinary` in [gate.py](../dev/gate.py) and [gate_replay.py](../dev/gate_replay.py) to compare the frozen switch and the ordinary continuation from vm-00190. This is a two-checkpoint baseline. The first-world weights stay fixed and the difference from them has no explicit decay. The selector still compares errors over the last eight observed frames. The stored `fast` choice means Ordinary, including ties. The [Makefile](../00192-switch-gate/Makefile) uses `PREVIOUS` for vm-00190, `GATED` for vm-00191 and `MIXED` for vm-00170. Run `make -j4 choices` before `make tables`. The scorer rebuilds the earlier Decay gate for comparison. `make check` recounts both selectors, `make replay` repeats four full records and `make media` shows both choices.

On separate recordings, all 40,960 decisions picked Frozen for old starts and Ordinary for new starts. At +16 new ball accuracy reached 63.95% versus 10.20% with decay, with old food unchanged at 34.23%. New food improved from 4.15% to 7.25% with no measured change to the 84.90% old ball score. That gain on new food did not meet the paired threshold. Test unannounced switches and less distinct worlds before relying on the selector in a continuous stream.

## Averaging across repeated switches

[vm-00193](../00193-cadence/README.md) reuses the Eight model and vm-00187 streams. [cadence_tape.py](../dev/cadence_tape.py) prepares two tapes per seed with uniform replay from each observed prefix. [cadence.py](../dev/cadence.py) uses deterministic CUDA graphs and fused AdamW. Use `--arm Tick` for alternating every tick, `Short` for 2k ticks and `Long` for 20k. `Balance` adjusts incoming weights in each feed-forward layer every 100 updates on the Short schedule. Seed 1 starts with Breakout, seed 2 with Discs. The H copies follow Live after every update with half-lives in optimizer updates. Reward and Control use actual paddle hits and a 512-court-update delay respectively. The copies never feed back into training.

Use the [Makefile](../00193-cadence/Makefile) and a fresh local `OUT`. Run `make -j4 tapes`, `make check-tapes`, `make parity`, `make train` and `make -j8 THREADS=4 score`. `PREVIOUS` points to vm-00187 and `MIXED` to vm-00170. With `FOLLOW=1` scoring waits for each atomic checkpoint. Monitor the training status since a missing checkpoint can leave a worker waiting. Run `make THREADS=4 tables check media activity` to finish. The phase labels in [cadence_eval.py](../dev/cadence_eval.py) give the last world trained. Each pair has two different exposure counts until the end of the cycle.

With 2k blocks H1000 improved all four +16 readings. H7000 helped the earlier skill more but reduced recent ball accuracy. The same averaging could not retain ball tracking after 20k ticks in Discs. Every-tick mixing with H1000 reached about 89% on balls and 32% on food. Reward timing was unresolved. The [activity check](../dev/cadence_activity.py) found that the top eight of 768 units in each layer accounted for 24.16% of squared activation with Balance versus 32.32% without it, with no consistent improvement in accuracy.

## Restoring whole modules

[vm-00194](../00194-parts/README.md) uses [parts.py](../dev/parts.py) with the Ordinary checkpoints from vm-00190. Each letter of `--mask` takes frozen (F) or updated (U) weights in encoder, transformer, decoder order. The [Makefile](../00194-parts/Makefile) uses `PREVIOUS` for vm-00190 and `MIXED` for vm-00170. Run `make -j8 score` on CPU, then `make tables check media`. [parts_check.py](../dev/parts_check.py) verifies the assemblies and recounts scores. The two unmodified models use their archived readings.

At 20k the best partial models found 0.25% of old balls and 1.25% of old food targets at +16. At 2k the old encoder and transformer with the updated decoder still found 28.88% of old food. This can reflect compatibility across modules. An inability to reuse one module after a switch cannot identify where the old skill was encoded.

## Compressed memories

[vm-00195](../00195-compressed/README.md) rebuilds the vm-00192 selector at 20k with a compressed earlier model. [compressed.py](../dev/compressed.py) takes `--fmt Half` for FP16, `Old4` and `Old8` for direct weights, or `Diff4` and `Diff8` for old minus current. For the integer formats a group of 64 uses one FP32 scale. [Makefile](../00195-compressed/Makefile) inputs are `PREVIOUS` (vm-00190), `GATES` (vm-00192) and `MIXED` (vm-00170). Run `make -j8 score` on CPU then `make tables check media`. The scorer uses the saved Ordinary errors for observed frames and the archived Ordinary forecasts. The [check](../dev/compressed_check.py) recounts choices and scores, and verifies packed files and decoded weights.

Both eight-bit formats took 4,370,496 extra bytes. Their largest shortfalls against the original selector were 0.79 points for Old8 and 0.40 for Diff8. Diff4 lost 3.57 points in one case. The difference format needs the exact reference weights that created it. The byte counts cover storage only. Inference uses the decoded model at full precision.

## Longer training and feedback from slow weights · vm-00196

[Task 00210](../tasks/00210-returns.md) and [the Makefile](../00196-returns/Makefile) extend the vm-00193 schedule. Use `cadence_tape.py --length 500000` for each uninterrupted stream. [returns_tapes.py](../dev/returns_tapes.py) checks full replay draws and the first 120,000 frames and draws against vm-00193. [returns_plan.py](../dev/returns_plan.py) names the schedules. [returns_train.py](../dev/returns_train.py) runs one arm and seed. `Return` runs to 1M. The four shorter schedules and `Feedback` stop at 240k. Use `--parity` on the GPU to check the two time scales against direct updates. Feedback shifts the provisional AdamW result toward the newly consolidated H3000 values before it can influence the next gradient. The optimizer moments persist.

[returns_eval.py](../dev/returns_eval.py) uses one CPU worker per arm, training seed and view. Use `--follow` on a live queue, then `--summary` once all workers finish. Keep the phase and training seed when reading a score. Only at the second phase are both worlds equally represented, and seed also changes the starting world. The long arm has intermediate snapshots outside both three-cycle comparison windows. The other arms use only the early window.

[Task 00212](../tasks/00212-familiarity.md) measures how much the slow weights move on seen and future segments. From vm-00196 use `make -f ../dev/returns_familiarity.mk -j2 THREADS=4 probes`, then the same Makefile with `summarize`. [The CPU probes](../dev/returns_familiarity.py) restore both AdamW states before each probe. Movement beyond the zero-displacement path includes inherited momentum. Future clips are distinct in time and may repeat earlier images. [The summary](../dev/returns_familiarity_summary.py) compares mean movements within each seed and world.

The [vm-00196 report](../00196-returns/README.md) recommends 250-tick visits with H4000 as a practical early reference. On the matched 2k schedule, longer training brought H7000 to 93.18% retained balls and 41.41% retained food. Feedback did not pass at 240k. In the [supplement](../tasks/00212-familiarity.md) returning to the other familiar world induced a larger change than moving to a later segment of the current one. The [encoder diagnostic](../dev/returns_codes.py) found a single saturated code across 512 histories for B100 seed 2 Live at 240k. Run with the production four CPU threads to match rounded errors. [Task 00211](../tasks/00211-fixed-mask.md) specifies the 50/50 learning masks.

## Fixed learning masks by world · vm-00197

[Task 00211](../tasks/00211-fixed-mask.md) assigns A to Breakout and B to Discs across all returns and both seeds. [Split](../00197-fixed-mask/README.md) and [Alternating](../00198-alternating-mask/README.md) share the partition, inputs and training budget. Run each in its own output folder. The commands below apply to both. Split needs the `OTHER` archive for Alternating when running `tables`, `check` or `media`. Its training and scoring are independent.

Split preserved the idle halves and optimizer states across 240 visits. Predictions still changed. It retained 0% on balls and 0.71% on food, with a clear deficit in recent ball accuracy against Ordinary (40.66% vs 77.24%). The food retention difference from Ordinary was unresolved under the two-seed rule. At the last pair on recording 1001, after Discs the model could reconstruct 47.22% and 64.68% of balls from the true clips in the two seeds but forecast none within two pixels. The reconstruction check reads actual future frames in a separate pass. Never include it in the forecast results.

## Alternating learning masks · vm-00198

[Task 00213](../tasks/00213-alternating-mask.md) tests the independent control. The [trainer](../dev/fixed_mask.py) gathers half of a dense gradient into one packed AdamW optimizer per half, with separate moments and bias correction clocks. Alternating uses A on odd updates and B on even updates across world switches. Count optimizer updates after the 31 warmup ticks in each stream. Each forward pass uses all the weights. A zero gradient would still let momentum move an idle weight.

From [vm-00198](../00198-alternating-mask/README.md), use a new `OUT` and run the [shared Makefile targets](../dev/fixed_mask.mk) in order. Run `prepare` once for the seed-211 partition, `test` and `parity` for CPU and GPU checks, then `train`, `score`, `tables`, `check` and `media`. Use `ORDINARY` for vm-00193 and `MIXED` for vm-00170. The [audit](../dev/fixed_mask_check.py) checks both halves at visit boundaries. The GPU parity check also checks the paused half between successive alternating steps. The [scorer](../dev/fixed_mask_eval.py), [recount](../dev/fixed_mask_recount.py) and [video](../dev/fixed_mask_media.py) share the vm-00193 exam protocol.

Accuracy on the just-practiced world averaged 0.02% on balls and 0.15% on food. The [post-hoc reconstruction check](../dev/fixed_mask_reconstruction.py) on recording 1001 at 238k and 240k found only one encoded history per checkpoint for Breakout in seed 2. Seed 1 had distinct codes and good food reconstructions after Discs despite missing every food forecast within two pixels on that recording. See the report for the separate diagnostic commands.

## World-specific prediction and learning · vm-00199

[Task 00214](../tasks/00214-routed-mask.md) uses the same partition as vm-00197. Routed zeroes inactive parameters in a single working buffer across the encoder, transformer and decoder. The packed halves retain all parameters and both optimizer states. With the true world provided, [Routed](../00199-routed-mask/README.md) retained 79.35% ball accuracy after Discs and 29.58% food accuracy after Breakout at +16. Both led Split and Ordinary. Recent ball accuracy against Ordinary was unresolved. The result tests separate paths within a fixed total parameter budget. The next study tested automatic selection at inference. Transfer between paths remains open.

Run the targets above from `00199-routed-mask`, setting `OTHER` to vm-00197. The `prepare` target copies the exact partition bits. The [trainer](../dev/fixed_mask.py) uses `--arm Routed`. The `make parity` target invokes `fixed_mask_parity.py --routed` against independently masked models. Use the effective checkpoint under `court/` or `discs/` for the **evaluated** world regardless of which world trained last. The combined state in `training.pt` is for restoring both halves. Loading it directly for forecasting activates the wrong weights.

The [scorer](../dev/fixed_mask_eval.py) requires the evaluated domain for Routed. The [training audit](../dev/fixed_mask_check.py) checks the idle probe hash through all visits and the [recount](../dev/fixed_mask_recount.py) verifies all forecast fields across each first-world checkpoint pair. Only the starting world has fixed exposure within the pair. The other gets 2,000 more ticks between the checkpoints. The [reconstruction check](../dev/fixed_mask_reconstruction.py) and [video](../dev/fixed_mask_media.py) follow the same convention.

## Choosing a path from recent errors · vm-00200

[Task 00215](../tasks/00215-automatic-mask.md) freezes the two vm-00199 paths at 240k. [Automatic selection](../00200-automatic-mask/README.md) chose correctly on 97.26% of eligible observations. After each hidden switch it picked the right path on every tick from observation 12 through 125. Regular +16 scores matched the supplied world at 84.11% on balls and 31.20% on food. The median +16 time rose from 6.35 to 13.86 ms. The original training used world labels.

Use the [Makefile](../00200-automatic-mask/Makefile) with a fresh `OUT`, `PREVIOUS` pointing to vm-00199 and `MIXED` to vm-00170. After `test`, run `choices` and `cost` in order on an idle card, then `make -j8 score` on CPU, `tables`, `check` and `media`. The [selector](../dev/auto_mask.py) saves both past errors and the choice. It compares predictions from the first 24 frames of each 32-frame window to the last eight. The [timing script](../dev/auto_mask_cost.py) uses batch size one. The [scorer](../dev/auto_mask_forecast.py) uses the latest 24 real frames across switches. Never reset history or choose a path from the scored future. Keep the CPU thread count at four to reproduce vm-00199's original batches.

The [summary](../dev/auto_mask_eval.py) and [recount](../dev/auto_mask_recount.py) distinguish the first correct choice from the beginning of an eight-choice run. At observations 7 and 8 every Breakout choice was correct, yet 69 returns slipped back at observations 9–11. Even correct choices can produce poor forecasts when history spans two worlds. The [media script](../dev/auto_mask_media.py) accepts `--chart-only` with `--image PATH` to draw the switch curves directly from saved choices.

## Choosing which half learns · vm-00201

[Task 00216](../tasks/00216-learning-mask.md) compares the lower recent pixel error (Auto) to the world of the last frame (Known). [With trained halves](../00201-learning-mask/README.md), 436 of 383,504 assignments differed, all in windows spanning switches. Both methods lost accuracy relative to vm-00199 at 240k. The automatic +16 phase means were within 1.26 percentage points of Known. From scratch B took all 479,752 examples in seed 1 and A took all in seed 2. The initial winner had every opportunity to improve, the other none.

Use the [Makefile](../00201-learning-mask/Makefile) with a fresh `OUT`, `PREVIOUS` pointing to vm-00199, `TAPES` to vm-00196 and `MIXED` to vm-00170. Run `prepare`, `test`, `parity`, `train`, `score`, `tables`, `check` and `media`. The [trainer](../dev/learning_mask.py) restores both optimizer states for Warm and uses the next 12k frames of each world. Cold uses the first 30k per world. Both start a fresh continuous replay memory, including mixed windows. Each replay draw competes again. A nonempty group takes one mean-loss optimizer step, regardless of size. Two winners in a batch can advance both clocks on one tick. The [parity check](../dev/learning_mask_parity.py) exercises every group size through reloads.

The [scorer](../dev/learning_mask_eval.py) accepts `--run` with optional `--follow` during training, or `--summary` to produce `skills.json`. Directory names `court` and `discs` mean paths A and B regardless of learned roles. Count the final 12k by update time, including draws originally observed earlier. The [training audit](../dev/learning_mask_check.py) writes `events.json` across all runs or checks a single `--run`. The [recount](../dev/learning_mask_recount.py) verifies both decisions. The [media tool](../dev/learning_mask_media.py) supports `--charts-only`. Keep the same four CPU threads as scoring when reproducing the video.

## Competing for training opportunities · vm-00202

[Task 00217](../tasks/00217-energy.md) tested six ways to give a losing path room to learn. [The joint start](../00202-energy/README.md) let each half learn on all eight rows for the first 500 batches. It gave a perfect split from scratch in both seeds. Fatigue and guaranteed bursts of new examples worked in combination, including when replay wins could defer a burst. Each by itself failed, as did surprise-triggered bursts. None cleared the forecast requirements. Applying a joint start to pretrained specialists cost one seed almost all its Breakout accuracy. Combining fatigue and hunger kept both roles but had similar forecast accuracy to raw competition.

Use the [Makefile](../00202-energy/Makefile) with a fresh `OUT`, the same `PREVIOUS`, `TAPES` and `MIXED` as vm-00201, and `CONTROL` pointing to vm-00201. The `train` target runs `cold`, `select` and `warm`. Other targets are `prepare`, `test`, `parity`, `score`, `tables`, `check` and `media`. The [policy](../dev/energy.py) gets pre-update errors only. It withdraws all help for the last 12k ticks. [Selection](../dev/energy_select.py) ranks the weakest pure group across both seeds and advances two distinct rules. In `events.npz`, choice 2 means both paths learn from the entire batch. Raw wins must come from the error array. The hunger clock tracks newest rows, so a path can earn a guarantee even when it has received many updates on replay. The [training audit](../dev/energy_check.py) counts both and checks the actual optimizer clocks. [Forecast scoring](../dev/energy_eval.py) still uses the raw winner. The [recount](../dev/energy_recount.py) verifies the original controls too. The [movie](../dev/energy_media.py) shows the first selected rule and both controls on seed 1.

## Joint start through 240k · vm-00203

[Task 00218](../tasks/00218-joint-long.md) continued ColdC from vm-00202 and ColdKnown from vm-00201. [Joint](../00203-joint-long/README.md) learned from every raw winner after the first 500 batches. During the 180k extension only 12 of 2,835,522 pure rows disagreed with the established roles, all replayed Discs examples. Joint averaged 79.30% ball and 28.26% food accuracy at +16 over six checkpoints. Known averaged 77.58% and 27.14%. All eight comparisons passed. Seed 2 after Discs trailed Known by 2.77 points on balls, or 3.86 points if the first checkpoint pair was dropped.

Use the [Makefile](../00203-joint-long/Makefile) with a new `OUT`. `JOINT` points to vm-00202, `KNOWN` to vm-00201, `PREVIOUS` to vm-00199, `TAPES` to vm-00196 and `MIXED` to vm-00170. The [continuation](../dev/joint_long.py) verifies the 60k prefix, restores both optimizer states, regenerates the full replay schedule and starts at tick 60,001. `events.npz` and `boundaries.jsonl` include the original 60k. [Training checks](../dev/joint_long_check.py) summarize only the new 180k. The [restart test](../dev/joint_long_parity.py) compares a reload against uninterrupted synthetic training. [Forecasts](../dev/joint_long_eval.py) include both individual paths and leave-one-cycle-out comparisons. The [recount](../dev/joint_long_recount.py) verifies the original endpoints too. The [video](../dev/joint_long_media.py) pairs the 60k and 240k predictions at each origin.

## Recruiting a third group · vm-00204

[Task 00219](../tasks/00219-recruit.md) · [Report](../00204-recruit/README.md) · [Makefile](../00204-recruit/Makefile). The partition in `recruit_model.py` divides the seed-211 permutation into equal thirds. Each path has its own packed weights, AdamW moments and clock. Route 2 always means C here. Precompute the three disjoint groups before calling the two-path update code, where an all-2 batch means joint learning. The synthetic CUDA check covers all splits and restoration with an unused group.

`recruit.py` uses the vm-00196 tapes and `orbit.py` generates a square on a circular path. Two labeled 240k starts keep C idle. Each branches to Plain, Hunger and Known for 100k. In `recruit_plan.py` a 500-tick wait for the newest example can earn the longest idle group up to 100 new examples. Replay always competes in Hunger. End guarantees at 328k. Use `recruit_check.py` for visit counts and `recruit_forecast.py --follow` for each frozen path. The reader checks the complete configuration with defaults. `recruit_eval.py` compares selected and individual paths, `recruit_recount.py` checks the raw records, `recruit_media.py` reproduces the charts and video. The additional `recruit_variation.py` check counts distinct +16 forecasts with labels. Its outputs and source have separate `SHA256VARIATION` manifests.

Plain gave C no updates. After Hunger stopped forcing assignments, B won at least 98.83% on every world for both new and replayed single-world windows. Hunger's best Orbit score of 28.42% came from B. Even with labels, the two 240k starting models each returned one fixed +16 image on Breakout. Verify starting skill before interpreting retention. A 2k visit also lasts long enough to trigger several guarantees on a familiar world.

## A larger spare and a novelty trigger · vm-00205

[Task 00220](../tasks/00220-spare.md) · [Report](../00205-spare/README.md) · [Makefile](../00205-spare/Makefile). `spare_model.py` restores vm-00203 LongKnown and adds a separately stored C with A's layout and independent initial values. Each group has 2,056,674 trainable parameters and its own optimizer state. A and C can occupy the same workspace coordinates at different times. Check the original two-path state and the separate packed C vector on reload. `spare.py` verifies the old probes, optimizer state and replay prefix. `spare_plan.py` calibrates individual 95th percentiles from raw wins on the final 40k new windows of the previous run. It gives C up to 100 new examples after 48 joint surprises in 64 ticks, ending on a natural win or loss of surprise, with starts at least 500 ticks apart. All replay remains competitive in both automatic branches.

The `labeled`, `score-control` and `control` targets check the first stage before `automatic` and `score-auto`. The training auditor, frozen scorer, comparisons, recount and media are in `spare_{check,forecast,eval,recount,media}.py`. They reuse the vm-00204 readers with the new layout. Confirm the two starting scores against vm-00203 and the final labeled tables against the first stage. Known missed the square criterion in seed 1. Both triggers first fired on the 48th Orbit observation, with 31 mixed windows among the qualifying errors. All 268 overrides went to pure Orbit examples. C never won naturally. B learned Discs and Orbit and Plain met the forecast criteria in both seeds. For future tests distinguish identifying the new world from sustaining enough updates for the spare to compete.

## Local competition before and inside the predictor · vm-00206

[Report](../00206-sparse-routing/README.md) · [Design and evidence](cortical-routing.md) · [Task 00221](../tasks/00221-sparse-routing.md) · [Makefile](../00206-sparse-routing/Makefile). From the experiment directory, set `OUT` to a fresh folder. `make -j2 run` uses `CARD1=0 CARD2=1`, `PREVIOUS` (vm-00205) and `TAPES` (vm-00196). `make test` checks synthetic cases. `make tables media` reads the archives with the CPU Python, writing pictures to `IMAGES` and the video to `OUT/videos`.

- `sparse_route.py` fits five ridge readouts to the recent-error choices of the three final Known specialists. It stores decisions, readouts, errors and overlap counts in `routes_{seed}.npz`. Only the open exams are scored. Both dense and sparse readouts recover the designated whole-scene path perfectly. One of ten per group gets both sides right in 99.76% of composites with a given seam. The sparse variants also use a new projection and nonlinearity. They do not isolate the effect of sparsity.
- `sparse_hidden.py` uses the designated path on recording 1001 and masks activations after GELU in all six blocks. `hidden_{seed}_{domain}.npz` keeps +16 images, detector arrays and the first four forecasts. Keeping five of 48 channels in each group cut ball accuracy from 88.69% to 25.00%. This still executes the dense layers.
- `sparse_dispatch.py` verifies the gathered readout and one actual predictor per clip on mixed batches, plus side selection on stitched histories. Set deterministic algorithms and disable cuDNN TF32 consistently to compare bytes. `sparse_tables.py` rebuilds scores with vm-00205 readers. `sparse_media.py` makes the forecast comparison and `sparse_signature.py` draws an example code and split.

## Local experts in the same movie · vm-00207

[Report](../00207-composite/README.md) · [Task 00222](../tasks/00222-composite.md) · [Makefile](../00207-composite/Makefile). `composite_world.py` crosses three square shades with three motion laws. Permutations are indexed in law order. Episodes are independent and `composite_train.py` removes all 31 initial ticks per episode from the update stream before sampling replay. A 60k run has 56,280 updates. Use `OUT` on local disk, `make test`, `make -j2 parity` then `make -j2 run` for both seeds. `CARD1` and `CARD2` default to PCI order 0 and 1. The model, replay and optimizer files for each run stay together. `make check` runs `composite_check.py`. From dev, `--run Fixed_s2 --through 20000` checks the matching prefix only.

- `composite_experts.py` replaces the third MLP. For Fixed, call `prepare` with exactly 24 observed or already predicted frames before each block. Future slots reuse the last tile choices. Uniform tiles have a default pair. Learned routes post-attention inputs including future slots. The load penalty is in the training update. Both use `composite_gemm.py` with Triton on the GPU, and the ordinary per-group linear operations on CPU. `composite_parity.py` checks activations, gradients and captured updates. Changing the width, number of branches or precision needs matching kernel changes.
- `make score` uses `composite_eval.py` at all nine saves. `make latency` times a warmed-up 32-frame forecast with resident inputs. Both use `EVALCARD`, defaulting to the second card. `composite_score.py` reads the +8, +16 and +32 images. Heavy blur can turn a light square into a missing or darker detection. `free_hit` drops the identity constraint but still depends on those detections.
- `make tables` writes `summary.json` and `ablated.json` with `composite_tables.py`. `composite_probe.py` checks whether tile position predicts motion and whether changing shade changes the pair. `make recount` uses `composite_recount.py` to read images again, check denominators, pair assignments, movie inputs and routing. `make media` uses `composite_media.py` for the held-out examples, curves and video, and `composite_routes.py` for the patch assignments. `IMAGES` defaults to `OUT/images`. All four recordings use matched trajectories across permutations.

On unfamiliar combinations at +16, Dense scored 12.54%, Fixed 14.10% and Learned 10.85%. Fixed beat Dense by 0.22 and 2.91 points in the two seeds. Both gates added latency. The learned pair was sensitive to changes in shade. Global balance hid a lower diversity of expert use at object centers. The probe is descriptive and uses repeated recolorings of the same trajectories.

## Motion history and persistent experts · vm-00208

[Report](../00208-motion/README.md) · [Task 00223](../tasks/00223-motion.md) · [Makefile](../00208-motion/Makefile). Set `OUT` to a new local folder and `PREVIOUS` to the vm-00207 archive including `SHA256RESULT`. Use the same PCI card variables and two Python environments as vm-00207. `make regression`, `make -j2 parity`, `make -j2 run`, `make score` and `make latency` train and evaluate Motion and Persist and time all ten checkpoints at 60k.

- `motion_model.py` uses the Fixed projection and votes on temporal changes. A tile is active if one pooled cell changes by more than two gray levels. `RADIUS=10` pixels, `DECAY=0.8` per four-frame grid, `HOLD=3` including the first choice. The optional `carry` from `prepare` holds the choices and ages of observed grids within one rollout. Pass it on only after an eight-frame step. Independent samples start from scratch. Both blank query grids use the last choices at the same positions. `composite_eval.py` retains the original behavior for models without carry.
- `make tables` runs `motion_eval.py` to reproduce the earlier summaries and merge the new runs. `motion_tracking.py` writes `tracking.json`. Use `pooled4` for the preselected retention metric, `last4` for forecasts after a crossing. `make links` runs the exploratory `motion_links.py` breakdown and compares both seeds. A link to a different tile can still follow another part of the same square. The center labels are evaluation only.
- `make check` uses `motion_check.py` to validate the reference checksums, replay, weights, predictions and pooled route statistics. For a finished training run use `--train-only --run Motion_s1` with the same output and previous folders. Run the full check after latency and tables. `make verify` runs `motion_verify.py` to regenerate the four new runs' saved forecast pixels, first-pass routes and movie inputs on the scoring GPU. `make media` uses `motion_curves.py` and `motion_media.py` for the two figures and movie. Frames show true positions with yellow corners during forecasts.

Persist improved adjusted pair retention by 24.97 points at observed tile crossings. At +16 it scored 14.20% on held-out combinations, close to Fixed at 14.10%, with higher latency. The persistence effect varied strongly across the five transitions. Reading only the last transition would have overstated it.

## Neighboring tiles vote together · vm-00209

[Report](../00209-cooperation/README.md) · [Task 00224](../tasks/00224-cooperation.md) · [Makefile](../00209-cooperation/Makefile). Set `OUT` to a fresh local directory, `PREVIOUS` to the vm-00207 archive and `MOTION` to the vm-00208 archive. Keep both checksum manifests. The PCI order, card variables, training schedule and Python environments match vm-00208.

- `coop_model.py` builds the same parameter layout as Fixed. `motion` gives a spatial gradient estimate of direction plus the total absolute pixel change. `groups` connects active edge neighbors within ten pixels of each other's change centers and with a directional cosine of at least 0.5. Four repeated matrix squarings find components, including indirect links. Members sum their votes. `shared_links` takes the previous link and three-grid timer from the strongest linked member. Use `components` on observed bytes to inspect membership separately from which experts won. Pair equality can occur without a spatial link. Grouping uses images alone.
- Use `make regression`, `make -j2 parity`, `make -j2 run`, `make score`, `make latency` and `make tables` in that order. `coop_eval.py` loads Dense and Fixed from vm-00207 and Persist from vm-00208 and compares earlier tables. `coop_tracking.py` writes `tracking.json` and `cooperation.json`. The latter separates shared pairs from true component membership. `coop_conflicts.py` writes `conflicts.json`, the exploratory split by whether either object enters its neighbor's center tile. The geometry is for evaluation only. `coop_flips.py` writes `flips.json` for the paired gains and losses when removing Coop's branches at 60k.
- `make check` uses `coop_check.py` for the independent CPU reconstruction. `--train-only` works after both trainings. Use the full check after the tables and timing. `make media` makes the chart with `motion_curves.py --cooperation` and the annotated still and movie with `coop_media.py`. `make verify` replays all scored Coop forecasts from checkpoints, including branch removals, and checks their saved pixels and first-pass expert assignments on the scoring GPU.

Adjusted pair retention at crossings rose by 42.44 points compared with Persist. Nearby distinct squares shared a pair 32.39% of the time versus 3.62%. A single tile can contain parts of two objects even when they are fully visible. Coop reached 13.86% at +16 against 14.20% for Persist, with extra latency. Removing both expert outputs at 60k changed the score by less than 0.2 points in either seed. The individual outcomes changed on 6.07% and 7.04% of eligible targets.

## Shuffle assignments at fixed expert workload · vm-00210

[Report](../00210-shuffle/README.md) · [Task 00225](../tasks/00225-shuffle.md) · [Makefile](../00210-shuffle/Makefile). Set `PREVIOUS`, `MOTION` and `COOP` to the complete vm-00207 through vm-00209 result folders. Use an empty local `OUT` and the original scoring GPU (`EVALCARD=1`, PCI order). `make regression`, `make run`, `make tables`, `make check`, `make media`, `make verify`. No training. Exact verification includes the software and device metadata.

- `shuffle_eval.py` takes `--name` with a frozen run such as `Coop_s1`. It records 12 distinct input grids in `routes_{tick}.npz`. `ids` has axes recording, assignment, origin, grid, tile, pair member. `active` omits the last axis. `source` prepends a draw axis to that mask's shape and stores the tile supplying each location. Do not index by the original permutation number. Only assignments 3–5 appear in these archives. Each of four draws cycles active tiles in random order and leaves inactive tiles untouched. The same rearrangement applies across overlaps and the two copied queries. The expert workload is identical. Later decisions use the normal forecast's schedule while the changed forecast advances on its own codes.
- `shuffle_tables.py` reads the normal, shuffled and removed results, writing `summary.json`. Positive deltas favor normal. Lost and gained are fractions of all eligible targets. `changed.effective` includes overlapping histories and blank queries, counting only active uses in the denominator. `shuffle_check.py` verifies per-grid pair counts and re-reads scored images. Use `--run Coop_s1` for a single run. `shuffle_curves.py`, `shuffle_examples.py` and `shuffle_media.py` make the figures and video. The two crops deliberately select a reversal in each direction. The nine full scenes retain the earlier visibility-based selection.

Shuffling Coop changed 71.65% of active uses, flipped 5.30% and 5.41% of individual +16 outcomes and lowered accuracy by 0.26 percentage points on average. Fixed lost 0.56 points in both seeds but also changed a greater fraction of assignments. Persist was nearly unchanged. The test cannot identify a learned motion specialty from a shuffle penalty alone.

## Expert corrections to frozen Dense · vm-00211

[Report](../00211-correction/README.md) · [Task 00226](../tasks/00226-correction.md) · [Makefile](../00211-correction/Makefile). Point `PREVIOUS` at the vm-00207 archive and `OUT` at a fresh local directory. Use `make regression`, `make -j2 parity`, `make -j2 run`, then `make score retention overlap tables check media verify` serially. Original PCI indices are `CARD1=0 CARD2=1 EVALCARD=1`.

- `correction_model.py` loads the matching Dense 60k checkpoint, freezes every tensor and reuses the frames and replay indices for an extra 60k ticks. Each save needs the original checkpoint whose hash is in `base_sha256`. The trainable part is a linear top-two gate and 20 local 192 → 192 → 128 GELU networks. Each takes the latest spatial code plus the next two Dense codes. The weighted sum changes both future codes. The existing grouped GPU kernel uses 64 padded output rows. Only the real 128 rows learn. The decoder is frozen but transmits the pixel gradient.
- `correction_eval.py` records four assignments per tile per clip. Every location participates in each spatial cycle. Move ranked IDs and leave mixing weights in place. Each shuffled forecast rolls forward its own corrected codes. `correction_tables.py` and `correction_check.py` compare the normal, shuffled and Dense paths, including matched reversals and dispatch counts. Use `--train-only` on the audit for just training. `correction_media.py` uses the earlier nine crossings and illustrates the first with a fixed destination tile. `make verify` needs the original device and software for exact reproduction.
- At +16 on unseen combinations, 17.63% corrected, 15.80% Dense and 5.35% shuffled. The correct assignments matter but the gain over Dense cleared two points in only one seed. Sensitivity to wrong experts need not imply a division of labor by motion. This covers the local corrections only. All tiles still run the frozen predictor.
- `correction_retention.py` measures the first assignment at 20k and at six late saves. Changes were −0.58 and +0.12 points. `correction_overlap.py` counts matched hits at 20k and 60k. Of the switch hits that Dense missed, 49/80 and 56/104 remained correct. Over 98% of later minibatches still contained the first assignment. A proposed replay-free test should check first-task acquisition and retention independently. At one window per update, 480k ticks would match the window count of these 60k lives but multiply optimizer steps by eight.

## Corrections without replay · vm-00212

[Report](../00212-latest/README.md) · [Task 00227](../tasks/00227-latest.md) · [Makefile](../00212-latest/Makefile). Use the vm-00207 archive for `PREVIOUS` and vm-00211 for `REPLAY`. From a fresh local `OUT`, run `make regression`, `make -j2 parity`, `make -j2 run`, then `make score tables check media verify` serially. Original PCI order is `CARD1=0 CARD2=1 EVALCARD=1`.

- `latest_model.py` uses vm-00211's frozen base, gate, experts and optimizer. It reads only metadata from the replay run during training. The trainer takes one contiguous 32-frame window at a time. The top-level `batch` field in `info.json` is 1. The nested model config still records Dense's original batch of 8. `starts.npy` contains every zero-based window start in order. The 960 episodes include the exact 120 original ones, then new episodes alternating assignments 1 and 2. Each has 469 eligible updates. Windows overlap by 31 frames. No historical samples are drawn.
- `latest_eval.py` freezes 19 saves and writes `forecast_{tick}.npz` with all six assignments, plus shuffle, route and movie archives at 60k and 480k. `latest_tables.py` reads both six-save means, individual endpoints, first-assignment hit turnover and controls. Archived Replay on seen assignments contributes only +16 here. `latest_check.py` independently repaints episodes, checks all steps, rereads the forecast images and verifies the summary. It also accepts `--train-only` and `--run Latest_s1`. `latest_media.py` compares both endpoints with both controls on the same nine observed crossings.
- At +16 on unseen combinations, 17.63% with replay and 16.40% without at 35k–60k. The margin in the second seed depends on the chosen saves. The 455k–480k mean fell to 14.11%, below Dense's 15.80%. First and current assignment scores both fell by over two points in both seeds. Neither seed gained two points over Dense on the first assignment by 20k. Weak acquisition and a general decline limit claims about forgetting. Matching the count of windows by extending the life multiplies the update count by eight and changes the mix of episodes.

## Slow copy of the gate and experts · vm-00213

[Report](../00213-slow/README.md) · [Task 00228](../tasks/00228-slow.md) · [Makefile](../00213-slow/Makefile). Use the same devices and archives as vm-00212, plus vm-00212 for `LATEST`, vm-00170 for `MIXED` and vm-00200 for `AUTOMATIC`. With an empty local `OUT`, run `make regression`, `make -j2 parity`, `make -j2 run`, then `make score tables check media trace switches worlds verify` serially.

- `slow_model.py` observes `latest_model.train` after each AdamW update. It uses the initial live weights, a 7,000-update half-life and float64 accumulation. The 19 float32 saves per seed need the original Dense checkpoint. No feedback or replay. `slow_eval.py` verifies the new live forecasts against vm-00212 and evaluates the average with its own routing. `slow_check.py` also accepts `--train-only`. It checks sampled coordinates against an independent sum, the live trajectory against the reference and the results of `slow_tables.py` against the forecast frames. `slow_media.py` shows the nine crossings.
- `slow_switch.py` records the first block's two ranked IDs and mixing weights at every tile with a rolling 24-frame context. Run `make trace` on the evaluation device before `make switches`. It compares consecutive unordered pairs and separates steps where both histories fit one visit. The input stream continues through each change of world. In the Breakout and Discs clip the live bank changed 13.07% of tile pairs within visits and 21.70% around switches. These worlds were new to the bank. `slow_worlds.py` shows vm-00200's two-path decisions for the same observations. The paths switch only after a change of world in this clip.
- The average cut variation across checkpoints in all 12 comparisons. Over 455k–480k, unseen +16 accuracy averaged 14.57% for Slow, 14.11% for Live and 15.80% for Dense. Neither version gained two points on the first assignment before the 20k switch. Both declined even on current assignments. A high cost of shuffling experts need not imply that they improve the base forecast.

## Two of twenty full Transformers · vm-00214

[Report](../00214-twenty/README.md) · [Task 00229](../tasks/00229-twenty.md) · [Makefile](../00214-twenty/Makefile). Use vm-00207 for `PREVIOUS`, vm-00212 for `LATEST` and vm-00170 for `MIXED`. With a fresh local `OUT`, run `make regression`, `make -j2 parity`, `make -j2 run`, then `make score tables check media verify` serially. Use the same PCI device order as vm-00212.

- `twenty_model.py` removes the predictor from the shared model and freezes the codec. Solo trains a full copy of the Dense Transformer. Twenty trains 20 copies, each with independent weights, Adam moments and a clock. A trained linear gate reads six spatially centered grids. Two winners predict the whole scene. The slots in the CUDA graph only hold those two IDs at that step. Check the graph against separate modules with `--parity`. The life uses one current window and a 0.00003 learning rate. The nested model config describes Dense's original training. The whole 60k tape was seen during pretraining.
- `twenty_eval.py` groups each batch by winning ID, recomputes the gate on each new block, and checks wrong schedules by moving each complete four-block sequence to another start. `twenty_tables.py` compares the same late saves as vm-00212. `twenty_check.py` audits selection clocks and rescored pixels. `twenty_media.py` displays the pair and mixing weights on continuous inputs and forecast examples. `twenty_figure.py` shows the fraction of updates involving each ID by 1k ticks.
- Unseen +16 accuracy averaged 15.37% for Twenty, 14.14% for Solo, 15.80% for frozen Dense and 16.40% for vm-00212. The drop when reassigning pairs was 0.93 and 0.13 points. Every ID participated, but one received just one of 24,576 evaluation slots at 60k in seed 2. Neither seed met the initial acquisition threshold. Training speed was about half of Solo's.

## Fixed random input router · vm-00215

[Report](../00215-random/README.md) · [Task 00230](../tasks/00230-random.md) · [Makefile](../00215-random/Makefile). With `PREVIOUS` from vm-00207, `TWENTY` from vm-00214, `MIXED` from vm-00170 and a fresh `OUT`, use the vm-00214 sequence of make targets. The original controls are read directly from their verified archives.

- `twenty_model.py --arm Random` freezes the initial linear router and omits its optimizer, penalty and load tracking. Two of twenty predictors train with their own AdamW clocks. The latest 24 frames still choose the pair. `twenty_eval.py` saves all four forecast block choices. `router_tables.py --end 60000` compares Random with Twenty, Solo and Dense. `router_check.py` checks every gate snapshot against initialization, re-scores the pixels and checks the matched choices. `router_media.py` shows paired timelines, usage and the nine crossing examples.
- The 35k–60k unseen +16 mean was 16.47% with the fixed gate. Its lead over the learned gate was 0.68 and 1.52 points. Its lead over Solo reached 2.03 and 2.62 points but depended on including the 55k save in seed 1. Pair reassignment gave similar scores to the original choices. The fixed gate shared weight more evenly. This leaves the effect of input-based selection unresolved.

## vm-00216 · Continuing the banks to 480k

[Report](../00216-long-bank/README.md) · [Task 00231](../tasks/00231-long-bank.md) · [Makefile](../00216-long-bank/Makefile). Add `LATEST` from vm-00212 and `RANDOM_INPUT` from vm-00215 to the vm-00215 inputs. Use a fresh `OUT`. Keep the same device for each seed.

- `long_bank.py` restores 60k weights, gate, load history, private AdamW moments and step counters. One new window per eligible tick gives 393,960 more updates without replay. The parity test uses one CUDA graph and an eager reference. `twenty_eval.py --end 480000` scores nine new saves. `router_tables.py` combines prefix and continuation, `long_check.py` verifies the restoration and scores, and `router_media.py` shows the two banks side by side.
- Over 455k–480k, unseen +16 accuracy averaged 16.96% for Fixed, 15.46% for Solo, 15.09% for Learned and 15.80% for Dense. No continued arm improved by two points in both seeds. One ID took over 99% of the forecast weight in each learned bank at 480k. Counting active IDs alone can obscure concentration. The report includes the weight recount.

## vm-00217 · Two random Transformers every 16 ticks

[Report](../00217-clock/README.md) · [Task 00232](../tasks/00232-clock.md) · [Makefile](../00217-clock/Makefile). Use the vm-00216 inputs and its results as `LONG_BANK`. The score, tables, check and media targets take `ENDS=60000` and then `ENDS=480000`, or both in sequence by default.

- `clock_bank.py` draws a distinct pair uniformly with equal weights. Time starts at zero and continues across episode boundaries. For a window starting at t the choice uses t + 23, its last observation. `clock_eval.py` advances eight ticks per block, reuses the same four schedules across saves and recolorings and uses draw zero for the videos. `clock_tables.py` averages scores over draws. `clock_check.py` reconstructs private optimizer counts and rescores the pixels. `clock_media.py` shows all three choices and weights.
- Clock led Learned on unseen +16 in every early seed-by-save comparison, averaging 16.01% versus 15.37%. With longer training the two seeds disagreed, averaging 15.28% versus 15.09%. Fixed led Clock on every late comparison at 16.96%, short of a two-point lead in both seeds. Clock changes selection, blending and persistence together. The owner's next proposal is to train two leaders and the highest-error predictor while challengers only forecast.

## vm-00218 · Best and worst incumbents against an outsider

[Report](../00218-challenge/README.md) · [Task 00233](../tasks/00233-challenge.md) · [Memory follow-up](../tasks/00233-memory.md) · [Makefile](../00218-challenge/Makefile).

- `challenge_bank.py` uses 20 independent six-layer Transformers, three updated once per newest complete 32-frame window. The initial calibration selects two best and one worst. Every 16 ticks one outsider forecasts eight frames without learning. After the forecast is scored against the actual frames, the outgoing trio has learned and an outsider that beat the best or lost to the worst takes that exact place. A new draw follows a failed challenge. Controls match the intervention times and pick the displaced seat uniformly. Cold has independently drawn weights and zero output projections. Initial forecasts tie. Warm imports the 60k vm-00217 Clock weights and private AdamW states. All use the frozen vm-00207 visual system and vm-00212 episode sequence without replay.
- `challenge_eval.py` and `challenge_tables.py` compare active teams and paired controls. `challenge_training.py` audits update identities, clocks and events. `challenge_check.py` recounts scores. `challenge_media.py` shows the three seats and the fourth contestant. `challenge_memory.py` probes single predictors and original IDs. Cold never trained on the withdrawn mapping, so its score there only tests transfer.
- At 395k–420k Warm averaged 15.16% versus 15.37% for matched random swaps. Cold averaged 0.35% versus 0.56%. Its stable pairs formed early but did not last. The original warm trios lost 4.00 and 2.44 points on the withdrawn mapping. Selection changes cost another 1.51 and 1.25 points. Accuracy fell on both current and withdrawn mappings for the average Warm predictor.

## vm-00219 · One visual interface for printed text and the two moving worlds

[Report](../00219-print/README.md) · [Task 00234](../tasks/00234-printed-world.md) · [Makefile](../00219-print/Makefile). Keep the Tiny Shakespeare input in `exp_00219/src/input.txt`. Allow `CORPUS` to point to an identical file. The code validates the digest and follows TextWorld's 90/10 split. Archived motion inputs come from vm-00196. The two reference weight sets are Shared in vm-00186 and Dense in vm-00207.

- `world/printed_glyphs.py` and `world/printed_world.py` render visible spaces and returns, one new character each tick. Unrevealed cells remain empty. `printed_read.py` scores the exact newly printed cell including a blank option. `printed_baselines.py` predicts with training frequencies and a bigram transition matrix. `printed_exam.py` keeps 64 held-out passages disjoint, with 128 origins per recording. A copied letter can match after a page cut, so retain a separate count excluding copy hits.
- `printed_check.py` and `printed_shared.py` test archived visual systems. `printed_train.py` trains a four-frame encoder and decoder from scratch at equal exposure with temporal contrast weighting. `printed_objects.py`, `printed_scores.py` and `printed_media.py` measure and show round trips. At 40k updates the shared model recovered 99.42% of balanced characters and 99.96% on the opening passage, 99.60% of visible balls and 100% of food discs. The older systems matched about 1.2% of the printed characters at best. The test includes real target clips. It does not establish any forecasting ability.

## vm-00220 · Competing Transformers across Breakout, Discs and printed Shakespeare

[Report](../00220-pages/README.md) · [Task 00235](../tasks/00235-three-worlds.md) · [Makefile](../00220-pages/Makefile). Keep this run tied to the frozen 40k vision weights in vm-00219. The first 90k motion images of the corresponding vm-00196 streams and printed training passages starting at 0 and 200,000 avoid the visual training slices. Text observations in the open exams come from 64 held-out passages.

- `pages_inputs.py` prepares the motion inputs. `pages_train.py` uses the vm-00218 Cold initialization and selection rule on episodes of 500 ticks. After 30 three-world cycles of 2k per world, Text leaves for 60k. The 240k test precedes the 6k Text return. Each seed sees 246k ticks. `pages_teams.py` chooses three-ID teams by world-specific wins in the last five full cycles, for evaluation only.
- `pages_eval.py` scores deployment, team substitutions and fixed 180k IDs. `pages_tables.py` separates changes in the original IDs from changes of team. `pages_audit.py` checks the training schedule and all decisions. `pages_check.py` recomputes outcomes from pixels. `pages_media.py` produces the activity and forecast movies.
- At 180k, both ball and food scores at +16 were at or below initialization. All three useful-specialization tests failed. The drop in exact +1 matches to 2.34% in each seed coincided with a return to mostly blank cells. Only 12 and 13 of 512 forecasts were both legible and correct before withdrawal, then 12 and 11. The strongest simple frequency reference was already ahead at 180k. Require acquisition before interpreting a decline as forgetting.

## vm-00221 · Edge quality versus representation size

[Report](../00221-width/README.md) · [Task 00236](../tasks/00236-visual-width.md) · [Makefile](../00221-width/Makefile). Use the shared visual data and weights from vm-00219. The four variants retain all 16 spatial tokens. Each float32 code for a four-frame clip uses 64 bytes times its channel count.

- `width_train.py` trains 16, 32 and 128 channels on exactly the same batches and reuses the original 64. `width_eval.py` and `width_check.py` count squared errors on both endpoints of every neighboring reference pair differing by at least 32 levels. Multiplicity matters. The signed recovered contrast can exceed 100%. `width_media.py` renders full frames and magnified details.
- The 32-channel code was the smallest within 10% of the best passing mean edge error. It used 2 KiB, half the 64-channel reference, with 3.00% more error. Doubling the reference width cut error 2.99%. No width preserved even 20% of edge contrast for unfamiliar moving squares. This one-seed sweep only tests reconstruction.
- `width_detail.py` and `width_history.py` compare individual letters and fixed-width earlier saves. `width_split.py` distinguishes solid food outlines, screen-aligned checks and dots. `width_motion.py` tracks two observed solid discs using pixels alone. `width_projection.py` extrapolates the resulting measurements for 16 ticks without learning. With straight motion throughout, 418 of 452 projections on raw frames were within two pixels, compared with 74 on reconstructions. This diagnostic uses four frames. The Transformer receives six clips of encoded frames and could use detail the decoder omits. `make gallery` packages the comparisons into `comparison.html`.

## vm-00222 · Training longer at fixed visual width

[Report](../00222-duration/README.md) · [Task 00237](../tasks/00237-visual-duration.md) · [Makefile](../00222-duration/Makefile). Inputs are the vm-00219 weights and corpus, vm-00221 comparison and follow-ups, vm-00196 tapes and vm-00186 motion exam registrations.

- `duration_train.py` replays the original vm-00219 updates to restore AdamW moments. It checks each saved checkpoint through 40k and all losses exactly before continuing the same draws and optimizer through 80k. Only the new endpoint includes the optimizer. Keep all previously frozen predictors paired with their original visual weights.
- `duration_eval.py` and `duration_check.py` reuse the vm-00221 criteria on five saves and independently check the motion and projection results. Mean edge error fell 8.79% and all recognition checks passed. Solid food contrast rose 2.57 points, short of the five-point goal. The straight-line calculation on decoded observations is a tracker diagnostic. The Transformer reads codes and can respond differently.
- `duration_media.py` generates a single-file `comparison.html`, PNG and movie with aligned frame details and magnified errors. In a CLI, open `~/data/research/visual-motor-agent/exp_00222/comparison.html` in a browser.

- For new three-world predictors, use `shared_vision.load()` to load the frozen vm-00222 80k checkpoint. Record `shared_vision.SHA256` alongside new predictions. Previous experiments retain the same visual interface used during their training. [Further visual work](../ARCHITECTURE.md#shared-vision-for-new-three-world-experiments-2026-12-20) is deferred.

- [Deferred forgetting comparison](../ARCHITECTURE.md#deferred-test-of-forgetting-with-frozen-and-live-vision-2026-12-20). From a common acquired checkpoint, continue learning with the encoder and decoder frozen or live. Compare pre-return forecast losses, intact and crossed visual pairs, and fixed versus selected predictor IDs. Check for drift in the visual representation as a possible cause.

## vm-00223 · Four fresh Transformers across the same three worlds

[Report](../00223-four/README.md) · [Task 00238](../tasks/00238-four-transformers.md) · [Makefile](../00223-four/Makefile). The first four predictor draws, world order, every input prefix and exam are paired with vm-00220 by seed. The visual system is the frozen 80k model from vm-00222. Four predictors compete for three places. The one outsider forecasts every 16 ticks within an episode and cannot learn on that window. Initial ties select 0, 1, 3.

- Pass `--size 4` to the training, evaluation, audit, scoring check and movie scripts. Tables infer the bank size. The default remains 20 for the original 40k interface. A small bank makes all trios overlap. The number of private optimizer updates per predictor increases fivefold on average. No added replay.
- Before withdrawal, deployed +1 accuracy was 4.88% and 5.86%, compared with 8.79% and 10.55% in the 20-model run and 15.23% for space. After withdrawal the original IDs lost 2.54 and 4.49 points. Switching teams moved the scores in opposite directions. After 6k ticks back fewer guesses were blank but no +1 hit passed clarity. We still lack prior acquisition for a forgetting claim.
- No useful two-seed specialization or +16 motion progress. More concentrated training is not evidence of spare or exhausted capacity. A capacity test should measure new learning and retention on fixed IDs with routing disabled, then compare fitting both skills together at matched data and different widths.

## vm-00224 · One Transformer and two text display rates

[Report](../00224-folio/README.md) · [Task 00239](../tasks/00239-text-rate.md) · [Makefile](../00224-folio/Makefile). The paired pilot uses one fresh predictor at a time and the frozen vm-00222 visual checkpoint. Both models use the same draw as vm-00223 seed 1 ID 0. Char reveals one letter per frame. Page replaces the entire 4 × 4 grid, so eight frames contain 128 arriving characters. Compare 48k and 48k for equal updates, 48k and 3k for equal training characters.

- `folio_data.py` pairs the first 32 target characters at each of 512 continuations. `folio_train.py` uses the existing Solo optimizer on each newest window. `folio_eval.py` scores held-out frames, matched characters, true-clip reconstructions, copy, space and bigram. `folio_check.py` independently regenerates frames and verifies training and all glyph counts. `folio_media.py` builds a standalone gallery and video.
- Char got 6.30% and Page 5.27% over the next eight characters. Both trailed space at 14.58%. Clear and correct rates were 0.98% and 2.20%. On supplied clips Char retained 99.99% and Page 22.67%. No full page survived intact. The four-frame visual interface was trained on slow changes in text.
- Further changes to the visual system are deferred. The exploratory `folio_positions.py` compares glyphs across times within a reconstructed clip. `folio_distribution.py` counts actual and predicted letters. The reader mapped 3,704 of 4,096 Page predictions to ‘o’. A frequency-weighted mean glyph is also closest to ‘o’. This coincidence suggests averaging as one possibility. Even accurate reconstruction does not guarantee that forecasts can preserve the same detail.

## vm-00225 · Hold each page for seven ticks

[Report](../00225-hold/README.md) · [Task 00240](../tasks/00240-hold-pages.md) · [Makefile](../00225-hold/Makefile). `held_data.py` keeps the display clock running through episode cuts. The original vm-00224 Page +1 is paired with Hold7 +7 on all seven ages of each of the same 512 continuation pages. The 24-frame history covers four or five pages. One Transformer, 48k ticks, same initialization and frozen vision.

- `folio_train.py --arm Hold7` selects the new input. `held_eval.py` forecasts the first eight frames. `held_scores.py` compares the first unseen page at onset and at +7, while `held_check.py` audits curves from the frames. `held_media.py` makes the gallery and movie.
- True-clip accuracy rose from 21.30% to 89.79% at +7 and reached only 65.87% at first appearance. The phase within a four-frame clip matters. The deployed model got 3.56% right at +7, below 4.99% on the original one-tick stream. Copying achieves 86.42% at +1 without learning any new text. Repetition reduces the number of distinct training characters.

## vm-00226 · A shift with an exact answer

[Report](../00226-shift/README.md) · [Task 00241](../tasks/00241-shift.md) · [Makefile](../00226-shift/Makefile). Each episode has a new random permutation of 16 distinct lowercase letters. Advance by one cell around a single ring every seven ticks. Reset timing with each episode. No shifted answer appears in the 24-frame history. All evaluation and training boards are distinct even allowing rotations.

- `shift_data.py` defines the boards. `shift_train.py` uses one fresh predictor and the existing flat AdamW implementation. `shift_eval.py` freezes it and saves all eight forecasts. `shift_scores.py` counts hits at +7, onset and +1. `shift_check.py` independently rebuilds traces, cases and scores. `shift_media.py` renders a movie and standalone gallery.
- After 48k ticks the +7 score reached 80.93%, with 529 of 896 pages exactly correct. At onset it reached 51.01%. A phase average masks the range from 4.64% to 100% at +7. The true-clip hit rate averaged 89.57%. Even with incomplete reconstruction this predictor acquired a measurable skill. This test uses a deterministic permutation with no language modeling.

## vm-00227 · Direct letter codes

[Report](../00227-symbols/README.md) · [Task 00242](../tasks/00242-symbols.md) · [Makefile](../00227-symbols/Makefile). Use `shift_train.py --mode Symbols` on the same boards with the same Transformer initialization. The 64 channels at each location represent four consecutive one-hot letter vectors. The fixed linear rendering of glyph deviations around the mean is differentiable. Call `shift_check.py --pixels` with the original vm-00226 run for matched counts.

- At 48k the shared glyph reader recovered 7.41% at +7, below Pixels at 80.93%. Raw argmax matches reached 1.24%. The previous page continued to dominate many guesses. At age zero the repeated clip can give an apparent inverse shift by copying the previous tick. A match with the opposite rule alone is inconclusive.
- The direct path changes code geometry, input processing and the mapping of prediction error into gradients. A single run cannot establish an inherent disadvantage for categorical input. In particular this compares two interfaces under a shared regression setup, without a categorical cross-entropy objective.

## vm-00228 · Reversing the shift

[Report](../00228-reverse/README.md) · [Task 00243](../tasks/00243-reverse.md) · [Makefile](../00228-reverse/Makefile). The `--parent` option on `shift_train.py` resumes vm-00226 at 45,024 updates including both AdamW moments. Use 96 new 500-tick episodes shifting left and 12 more shifting right. Only the latest complete window trains. The two tests pair opposite histories ending on identical grids. At +7 every cell needs different answers in the two tests.

- Rightward accuracy fell from 80.93% to 4.16% within the first 3k ticks. Leftward accuracy was still 5.52%. After 48k ticks moving left, the scores were 0.26% right and 84.47% left. The model gave the left answer under both histories in 11,627 of 14,336 cells. Six thousand ticks back on the right reversed the preference, with 85.34% right and 0.27% left.
- This loss can occur while visual weights stay fixed. The run cannot measure how much additional forgetting live visual training would cause. The model recovered quickly when trained again. To test whether a single predictor can condition on history, the next proposal is to alternate directions across episodes and check both answers on each paired grid.

## vm-00229 · Alternating directions

[Report](../00229-alternate/README.md) · [Task 00244](../tasks/00244-alternate.md) · [Makefile](../00229-alternate/Makefile). Use `switch_train.py` for a schedule of R and L, one per 500-tick episode. Keep the vm-00226 predictor, optimizer, frozen vision and episode starts. `switch_scores.py` joins the right and left forecasts at +7 by grid, age and cell in pairs.json. `switch_check.py` independently replays samples, reconstructs the training sequence and recounts the scores. `switch_media.py` shows the last two checkpoints and both histories together.

At 95.5k ticks the rightward test scored 25.84% and leftward 11.26%. After one leftward episode that became 10.72% right and 27.51% left. Only 54 of 14,336 paired cells were right for both histories at the end. The same grids in the blocked comparison gave 17 pairs. Under either schedule joint use of the two directions was rare after 96k ticks. Use the lower score at the last two saves to avoid choosing a favorable phase.

## vm-00230 · What changes with five times the exposure?

[vm-00230](../00230-long-alternation/README.md) · [Plan](../tasks/00245-long-alternation.md) · [Makefile](../00230-long-alternation/Makefile). The run alternated every 500 ticks for 480k ticks. At 480,000 ticks, 88.58% right and 88.67% left at +7. Joint accuracy was 86.56%.

The lower of the last two joint scores was 86.18 percentage points higher than at 96k. This is a material gain under the planned comparison. The model saw more fresh grids as well as more updates. A change here cannot be attributed to either factor alone.

## vm-00231 · Does alternating after each update help?

[vm-00231](../00231-interleave/README.md) · [Plan](../tasks/00246-interleave.md) · [Makefile](../00231-interleave/Makefile). The run alternated updates between two live streams. Joint success at 96k rose from 0.38% to 50.71% in this comparison. At 480,000 ticks, 89.15% right and 89.20% left at +7. Joint accuracy was 86.80%.

At 96,000 ticks paired accuracy was 50.71% against 0.38% in [vm-00229](../00229-alternate/README.md). The result is a material gain. At 480,000 ticks paired accuracy was 86.80% against 86.56% in [vm-00230](../00230-long-alternation/README.md). The result is below the ten-point margin for a material difference.

Both comparisons use equal numbers of windows at the shared endpoint. The two final checks here both follow a left update, a thousand ticks apart. They measure stability across recent training, without comparing opposite visit endings. Device-dependent numerical differences may also affect the trajectory. Treat any difference below ten points as inconclusive.

With both adjacent checks required, 96,000 ticks passed reliability and failed the strong criterion. 480,000 ticks passed reliability and passed the strong criterion.

## vm-00232 · Can the predictor retain both shifts after 480k alternating ticks?

[vm-00232](../00232-gap-480k/README.md) · [Plan](../tasks/00247-gap-480k.md) · [Makefile](../00232-gap-480k/Makefile). The run withheld leftward motion for 240k ticks after 480k alternating ticks. After 480k alternating ticks, left accuracy went from 88.67% to 35.44% over 240k right ticks. It reached 89.06% after 6k left ticks.

The left score was 87.14% after 48k ticks away. By the end of the absence it was 53.24 percentage points lower relative to the start, so it declined by at least ten points and finished above the exact-score floor. Its lowest observed value during the absence was 35.44% after 240,000 ticks. That minimum met the exact-score floor. Rightward accuracy at the start, after 48k and at the end of the absence was 88.58%, 89.27% and 88.67%, respectively.

After 2k ticks back, leftward accuracy reached 87.59%. After 6k it met the return criterion of at least 86.67%. These are scores after further learning. The last pair of saves measures the return phase only. The age and legibility tables also refer to the return. The loss test uses a 16.25% floor on exact hits. Full acquisition also requires clear hits.

## vm-00233 · Can the predictor retain both shifts after 192k alternating ticks?

[vm-00233](../00233-gap-192k/README.md) · [Plan](../tasks/00248-gap-192k.md) · [Makefile](../00233-gap-192k/Makefile). The run withheld leftward motion for 240k ticks after 192k alternating ticks. After 192k alternating ticks, left accuracy went from 78.42% to 0.18% over 240k right ticks. It reached 84.15% after 6k left ticks.

The left score was 0.25% after 48k ticks away. By the end of the absence it was 78.24 percentage points lower relative to the start, so it fell below the 16.25% exact-score floor. Its lowest observed value during the absence was 0.16% after 144,000 ticks. That minimum was below the exact-score floor. Rightward accuracy at the start, after 48k and at the end of the absence was 71.63%, 89.20% and 89.42%, respectively.

After 2k ticks back, leftward accuracy reached 18.06%. After 6k it met the return criterion of at least 76.42%. These are scores after further learning. The last pair of saves measures the return phase only. The age and legibility tables also refer to the return. The loss test uses a 16.25% floor on exact hits. Full acquisition also requires clear hits.

With a 480k lead-in, [vm-00232](../00232-gap-480k/README.md) changed from 88.67% to 35.44% over the same duration. The starting skill levels and the exact grids during the interruption differ. This comparison cannot attribute a difference solely to duration.

## vm-00234 · What survives 4,000 ticks away?

[vm-00234](../00234-visits-4000/README.md) · [Plan](../tasks/00249-visits-4000.md) · [Makefile](../00234-visits-4000/Makefile). The run switched every 4,000 ticks. At 480,000 ticks, 72.65% right and 89.56% left at +7. Joint accuracy was 71.76%.

Compared with [vm-00230](../00230-long-alternation/README.md), the lower joint score was 28.80 percentage points lower. This is a material decline. Rightward accuracy went from 89.45% before the final 4,000-tick left visit to 72.65% after it. The acquired rightward skill declined by at least ten points.

## vm-00235 · What survives 24,000 ticks away?

[vm-00235](../00235-visits-24000/README.md) · [Plan](../tasks/00250-visits-24000.md) · [Makefile](../00235-visits-24000/Makefile). The run switched every 24,000 ticks. At 480,000 ticks, 0.38% right and 89.73% left at +7. Joint accuracy was 0.29%.

Compared with [vm-00230](../00230-long-alternation/README.md), the lower joint score was 86.27 percentage points lower. This is a material decline. Rightward accuracy went from 88.30% before the final 24,000-tick left visit to 0.38% after it. The acquired rightward skill declined by at least ten points.

## vm-00236 · Does the spacing of returns matter?

[vm-00236](../00236-irregular/README.md) · [Plan](../tasks/00251-irregular.md) · [Makefile](../00236-irregular/Makefile). The run shuffled directions in balanced groups. At 480,000 ticks, 89.21% right and 89.24% left at +7. Joint accuracy was 86.66%.

Compared with [vm-00230](../00230-long-alternation/README.md), the lower joint score was 0.10 percentage points higher. This is below the ten-point margin for a material difference. The schedule contained 562 switches. The longest uninterrupted visit was 3,500 ticks. The visit lengths, number of switches and assignment of directions to grids all changed, so this comparison cannot isolate unpredictability.

## vm-00237 · Does decay toward slow weights help?

[vm-00237](../00237-memory/README.md) · [Plan](../tasks/00252-memory.md) · [Makefile](../00237-memory/Makefile). The run combined fast decay and slow consolidation during 4,000-tick visits. At 480,000 ticks, 0.29% right and 89.96% left at +7. Joint accuracy was 0.20%.

Compared with [vm-00234](../00234-visits-4000/README.md), the lower joint score was 57.56 percentage points lower. This is a material decline. This single schedule was chosen using the earlier results. A change could reflect altered effective learning speed as well as consolidation. No reward or direction signal controlled the transfer. All tests used the live predictor. A separate test of slow weights alone would address a different question.

Slow weights started with a Euclidean norm of 84.9796. The fast component started at zero. At the last save the slow norm was 87.4187 and the fast norm was 1.0546, or 1.21% of the slow norm. Both components were finite at every save. Norms describe parameter changes, without measuring how much knowledge each component contains.

## vm-00238 · Ordinary weights over 1.2 million ticks

[vm-00238](../00238-extended-ordinary/README.md) · [Plan](../tasks/00253-extended-ordinary.md) · [Makefile](../00238-extended-ordinary/Makefile). The run extended the ordinary run to 1.2 million ticks. At 1,200,000 ticks, 86.07% right and 89.26% left at +7. Joint accuracy was 84.91%.

The final comparison with [vm-00234](../00234-visits-4000/README.md) was 19.91 percentage points higher, a material gain. The optimizer state, losses and forecasts matched the shorter reference at 480k. This single trajectory changes both the number of updates and the number of fresh starting grids.

## vm-00239 · Fast and slow weights over 1.2 million ticks

[vm-00239](../00239-extended-consolidating/README.md) · [Plan](../tasks/00254-extended-consolidating.md) · [Makefile](../00239-extended-consolidating/Makefile). The run extended the fast and slow run to 1.2 million ticks. At 1,200,000 ticks, 8.45% right and 89.14% left at +7. Joint accuracy was 8.29%.

The final comparison with [vm-00237](../00237-memory/README.md) was 0.99 percentage points higher, below the ten-point margin for a material difference. The optimizer state, losses and forecasts matched the shorter reference at 480k. This single trajectory changes both the number of updates and the number of fresh starting grids.

Compared with [vm-00238](../00238-extended-ordinary/README.md) at 1.2 million ticks (77.67%), the lower joint rate was 76.49 percentage points lower. This is a material decline. Both runs started from the same predictor and used the same windows. Feedback also changes the effective update rate. At initialization the slow norm was 84.9796 and the fast norm was zero. At the final checkpoint the slow and fast norms were 89.8454 and 1.0640, respectively. All saved norms were finite.

## vm-00240 · One predictor for shifts and fixed substitutions

[vm-00240](../00240-substitution/README.md) · [Plan](../tasks/00255-substitution.md) · [Makefile](../00240-substitution/Makefile). The model kept fixed substitutions after 240k ticks on right shifts alone. Substitution accuracy at +7 was 88.25% before the gap and 89.14% afterward. Of 11,602 disagreement cells solved under both histories, 11,537 were also solved at the end of the gap. A common lookup across the two latest pages can still solve both tasks.

The 500-tick alternation lasted 960k ticks with ordinary AdamW and frozen vm-00222 vision. The final 6k return measures relearning. The new `cross_data` and `cross_train` modules create fresh predictors for the single-world control and the alternating run. The `cross_eval` forecasts, `cross_scores` tables, `cross_check` audit and `cross_media` comparison use only open exams. Run `cross_retention.py` after scoring to follow identical hits. All 65 lost pairs at the end of the gap came from pages that had just changed. Every page contains exactly one of each letter, allowing a common transition lookup. Distinct stored rules remain unproven.

## vm-00241 · A long absence from moving Discs

[vm-00241](../00241-discs/README.md) · [Plan](../tasks/00256-discs.md) · [Makefile](../00241-discs/Makefile). The model learned rightward letter shifts and moving Discs before a 240k letter-only gap. Food accuracy at +8 fell from 55.91% to 8.59%. It returned to 48.10% after 2k Discs ticks and 49.32% after 6k. The same initial predictor and A frames as vm-00240 gave a different retention outcome. The visual weights stayed frozen.

Use the original seed 1 Discs tape from vm-00196 and the frozen 80k shared vision from vm-00222. The `cross_discs` module reads food and poison at +8 across four open recordings. The `cross_retention` module pairs the same food targets through the gap and splits them by recorded turns. Of 1,145 pre-gap hits, 131 were still correct after the gap. The local template search matched 774 of the lost hits outside tolerance and missed 240. The quick rebound is compatible with residual knowledge. The fresh control saw another segment and does not identify the mechanism.

## vm-00242 · Relearning after clearing AdamW state

[vm-00242](../00242-recall/README.md) · [Plan](../tasks/00257-recall.md) · [Makefile](../00242-recall/Makefile). The experiment found that prior Discs training still helped after the long gap and an AdamW reset. Food accuracy rose from 8.59% to 43.31% in 500 ticks and 48.97% at 2k. Two controls reached 1.46% and 1.07% at 2k.

The recall_train module restores the prior predictor while clearing optimizer state for Experienced and Letters. Fresh shares their frozen vision. All three see identical Discs frames 480,000 to 485,999. Use recall_scores for the two gain comparisons, recall_check for an independent CPU audit and recall_media for the video and gallery. The pre-trained predictors came from vm-00241 and vm-00240 at 1.2M. Useful information in the weights survived a major loss of measured accuracy. This does not identify where the information is stored.

## vm-00243 · Letter retention during Discs training

[vm-00243](../00243-reverse-gap/README.md) · [Plan](../tasks/00258-reverse-gap.md) · [Makefile](../00243-reverse-gap/Makefile). The experiment found forgetting in the reverse direction. A fell from 88.09% to 2.75% after 240k ticks of Discs alone. By 96k no complete letter pages were correct. Food finished at 59.23% within two pixels at +8.

Use `make tape` to extend the original seed 1 stream through frame 719,999. The first 500,000 frames reproduced vm-00196 exactly. Reverse used only new frames and continued both optimizer moments and clock. A first fell below 16.25% at the 144k check. Compare trajectories with vm-00241 separately because the thresholds and score units differ. No return to A was trained.

## vm-00244 · Spacing a fixed budget of new Discs experience

[vm-00244](../00244-reminders/README.md) · [Plan](../tasks/00259-reminders.md) · [Makefile](../00244-reminders/Makefile). The experiment found that six 1k Discs visits, one after every 40k letter ticks, gave the highest minimum food score before a visit. That score of 45.36% beat 8.64% with a single visit but missed the 45.91% floor. A single 6k visit gave the highest final score at 49.41%.

All schedules continued the same vm-00241 optimizer and predictor from 960k. Use `recall_train` for the five G schedules, `recall_scores` for all pre-visit minima and `reminder_plot` for the chart. This used new Discs experience. Changing gap size and visit duration together does not separate their effects. At equal total exposure, the single and two-visit endpoints were within six food hits. The first test to try with stored replay is the six-visit schedule.

## vm-00245 · Single-group restoration after forgetting

[vm-00245](../00245-restore/README.md) · [Plan](../tasks/00260-restore.md) · [Makefile](../00245-restore/Makefile). The experiment recovered 31.27% of the Discs food gap by restoring the first Transformer block, with no learning. Food accuracy rose from 8.59% to 23.39%. No single group restored half of the lost score.

Swap uses checkpoint numbers as variant IDs. Zero is the degraded predictor, 1–6 replace a Transformer block, 7 replaces the input and embeddings, 8 replaces output and final normalization, and 9 is the original. The groups partition all 2,699,200 parameters. A hybrid can improve because of directly restored information or changes in how the other weights are used. Use `trace_train`, `trace_scores`, `trace_check` and `trace_media` for these studies.

## vm-00246 · Six visits made from stored Discs episodes

[vm-00246](../00246-replay/README.md) · [Plan](../tasks/00261-replay.md) · [Makefile](../00246-replay/Makefile). The experiment kept food accuracy at or above 41.65% before every replay visit, using 6k stored Discs frames during 240k letter ticks. Fresh visits had a 45.36% minimum and uninterrupted letter practice reached 8.64%.

Replay uses the same 480 A episodes as G40. Select twelve old 500-tick Discs episodes with NumPy default_rng(261), without replacement, and replay a pair after each 40k A block. It is a fixed-budget comparison with the same 230,748 updates. The endpoint ordering differed from the worst pre-visit ordering. Repeat with other episode draws before drawing conclusions about small differences.

## vm-00247 · Slow weights initialized from a trained predictor

[vm-00247](../00247-consolidate/README.md) · [Plan](../tasks/00262-consolidate.md) · [Makefile](../00247-consolidate/Makefile). The experiment kept 54.25% food accuracy after 240k letter ticks with fast and slow weights and no replay. Slow weights alone reached 54.44% and ordinary training reached 8.64%. Both skills were already familiar.

Put the trained 960k predictor in slow weights and start with a zero fast residual. Keep the ordinary AdamW state and apply the vm-00239 update after each step. The half-lives are 3,000 updates for slow transfer and 1,000 for residual decay. Of 1,145 original hits, the combined predictor retained 1,012 and G240 retained 128. The combined predictor moved about one third as far in parameter space. Compare with ordinary AdamW at a lower rate and test acquisition of a new skill before attributing the gain to separate timescales.

## vm-00248 · Relearning after a million ticks of letters

[vm-00248](../00248-long-gap/README.md) · [Plan](../tasks/00263-long-gap.md) · [Makefile](../00248-long-gap/Makefile). The experiment found that 750k and 1M letter ticks left identical food scores of 0.20%, yet 2k ticks back in Discs brought them to 21.97% and 4.49%. The million-tick copy reached 29.25% by 6k, ahead of both controls.

Continue the 1.2M checkpoint of vm-00241 with its optimizer for 760k A ticks. At each return, copy the predictor, reset AdamW and train on the 6k Discs ticks used in vm-00242. The main run stays on A throughout. At 2k back the food scores were 48.97%, 37.84%, 21.97% and 4.49% after 240k, 500k, 750k and 1M ticks away. The last branch missed the ten-point advantage test on both absolute level and gain. The later advantage at 6k is secondary. The old controls lack the additional A experience.

## vm-00249 · Quarter-rate AdamW as a retention control

[vm-00249](../00249-quarter/README.md) · [Plan](../tasks/00264-quarter.md) · [Makefile](../00249-quarter/Makefile). The experiment found that quarter-rate AdamW kept food accuracy at 54.35% after 240k familiar letter ticks. Fast and slow weights reached 54.25% and ordinary full-rate training reached 8.64%.

The control uses the original trained weights, moments and step from vm-00241 at 960k. For the first 32 updates the per-tensor AdamW reference matches the captured optimizer at the specified rate. Weight distances from the fork were 10.89 at quarter rate, 10.02 with fast and slow weights and 30.20 at full rate. A lower ordinary rate suffices for retention on this familiar task. Include a lower-rate control in future claims about consolidation.

## vm-00250 · Substitution after learning shifts and Discs

[vm-00250](../00250-third-rule/README.md) · [Plan](../tasks/00265-third-rule.md) · [Makefile](../00250-third-rule/Makefile). The experiment found fast and slow weights learned substitution quickly while retaining 51.95% food accuracy, versus 19.34% for ordinary training. All three methods lost the original shift rule.

Train on vm-00240 D only, starting from the vm-00241 960k predictor. Compare Standard, Reduced and Dual on identical sequences and contexts. All methods passed 70% at the first 500-tick checkpoint and all failed joint retention. The exploratory balance_onset.py replay samples 14 states within the first episode and checks all 469 loss pairs and the endpoint against the main run. At update 96 Dual reached 77.18% on D, Reduced just 20.01%. At 96k all three gave the D answer on roughly four in five disputed cells in A histories. Matching probes on conflicting histories are essential.

## vm-00251 · Fast and slow weights with stored episodes

[vm-00251](../00251-dual-replay/README.md) · [Plan](../tasks/00266-dual-replay.md) · [Makefile](../00251-dual-replay/Makefile). The experiment reached 60.16% food accuracy with fast and slow weights plus replay before the last visit, versus 54.25% without replay. After that visit combined accuracy fell to 56.10% while slow weights alone scored 60.50%.

DualReplay repeats the vm-00246 replay draw and schedule with the vm-00247 split. At 240k A ticks and 5k replay ticks it had 1,232 food hits versus 1,111 for Live. The last visit cost 83 combined hits. In a separate diagnostic, replay_slow.py checked 1,238 slow hits before that visit and 1,239 afterward. Read both predictors around a visit and keep the final post-visit score separate from retention before each visit. Quarter-rate replay is an open control.

## vm-00252 · Fast and slow weights through a million ticks without Discs

[vm-00252](../00252-long-dual/README.md) · [Plan](../tasks/00267-long-dual.md) · [Makefile](../00252-long-dual/Makefile). The experiment found that fast and slow weights delayed forgetting. After a million ticks away from Discs, food accuracy was 17.77% with both components, 18.21% with slow weights and 0.20% with ordinary training.

Long inherits vm-00247 Live at 240k with its actual fast residual, float64 slow weights and optimizer state. Continue on the same 1,520 A episodes as vm-00248 Main. The food score fell to 44.82% at 500k, 30.86% at 750k and 17.77% at 1M. The slow-only score tracked the combined score within 1.37 points. These results cover unassisted performance on one seed. A million-tick quarter-rate control remains open.

## vm-00254 · Quarter-rate AdamW with Discs replay

[vm-00254](../00254-quarter-replay/README.md) · [Plan](../tasks/00269-quarter-replay.md) · [Makefile](../00254-quarter-replay/Makefile). The experiment found that quarter-rate AdamW with replay matched fast and slow weights with replay before visit six. They scored 1,231 and 1,232 food hits out of 2,048. Immediately after replay they scored 61.52% and 56.10%.

SmallReplay uses the vm-00246 sequence and vm-00241 starting optimizer state with AdamW at 0.0000075. Its minimum pre-visit food score was 56.93% versus 56.98% for DualReplay, and the minimum A score was 87.63%. Compared with vm-00249 Quarter, it gained 118 food hits distributed across all four recordings, with extra updates. The final visit gave SmallReplay 29 more hits while DualReplay lost 83. Compare at the same time relative to a visit. revisit_train.py implements the schedules. revisit_scores.py applies the planned tests, revisit_check.py recounts them, and revisit_verify.py restarts training after each nonterminal checkpoint. revisit_media.py and revisit_plot.py regenerate the gallery, video and figures.

## vm-00253 · Interleaved shift reminders during substitution learning

[vm-00253](../00253-rehearse/README.md) · [Plan](../tasks/00268-rehearse.md) · [Makefile](../00253-rehearse/Makefile). The experiment recovered part of the original letter shift by replaying one old window per sixteen substitution updates. Quarter-rate AdamW reached 69.13% on shifts versus 6.54% without reminders. All three methods lost the shift initially and missed the retention target.

Each 16-episode block of new substitutions used all 469 ordered windows of one previously observed A episode. The trials add 5,628 updates to vm-00250. The two histories have identical last grids. Gentle reached 66.06% joint correctness on the 13,349 disagreements versus 0.55% without replay. Gentle and Split held food within ten points of the fork without reusing Discs. Neither kept A within five points. Compare the 48k, 72k and 96k checks together. Split scored 59.93%, 16.79% and 62.27% on joint correctness.

## vm-00255 · Prediction error as a signal for slow transfer

[vm-00255](../00255-adaptive/README.md) · [Plan](../tasks/00270-adaptive.md) · [Makefile](../00255-adaptive/Makefile). The experiment found that sustained error briefly accelerated slow transfer on new substitutions. Shift accuracy still fell to 6.42% by tick 500. Food gains over fixed transfer were 1.66 points on substitutions and 0.88 points on familiar shifts.

SurpriseD and SurpriseA use an exponential average of clipped relative error with a 32-update half-life over a baseline with a 4,096-update half-life. Slow transfer ranges from 0.25 to 4 times the vm-00247 value. Averages were 0.78 and 0.83 times fixed over the two runs. SurpriseD ended with 88.34% on substitutions and 0.45% joint correctness on disagreements. SurpriseA ended with 87.60% on shifts and 55.13% on food. The fixed A control ran on another GPU. Match the average transfer in a fixed control before crediting timing for any improvement.

## vm-00256 · One million shift ticks with sparse Discs replay

[vm-00256](../00256-long-replay/README.md) · [Plan](../tasks/00271-long-replay.md) · [Makefile](../00256-long-replay/Makefile). The experiment kept food accuracy near its starting 55.91% after a million letter ticks with fast and slow weights and sparse replay. Before visit 25 it scored 55.96% versus 17.77% without replay. After the visit, combined accuracy fell to 44.24% while slow weights alone reached 57.18%.

Visits continues vm-00251 with 19 more visits, the inherited fast residual and optimizer, and the same 760,000 A ticks as vm-00252. The combined predictor scored at least 55.76% on food across the 25 pre-visit checks. Late pre-visit accuracy averaged 56.50% versus 59.16% early. Of 1,145 original hits, 930 remained correct before visit 25 versus 302 without replay. A matched total can hide changes on individual targets. VisitSlow reads the slow component at six selected checkpoints. The report includes code to pair target hits before and after replay. Keep post-visit scores separate and compare against quarter-rate replay before attributing the result to the split.

## vm-00257 · Quarter-rate replay over a million ticks and recovery after visits

[vm-00257](../00257-recovery/README.md) · [Plan](../tasks/00272-recovery.md) · [Makefile](../00257-recovery/Makefile). The experiment found that quarter-rate AdamW with sparse replay held food accuracy at 59.52% after one million letter ticks versus 55.96% for fast and slow weights. The combined predictor dropped at least five points after 15 of 25 replay visits. All 15 were back within two points or better by 2,000 letter ticks.

recovery_train.py continues vm-00254, reconstructs visits from vm-00251, vm-00254 and vm-00256 and follows the last one for 10k more A ticks. recovery_eval.py saves +7 glyph and +8 Discs images for all 375 readings and eight-frame examples. recovery_scores.py measures the first return to within two points after a five-point food drop. recovery_check.py independently audits counts and trajectories. recovery_verify.py restarts all 50 visits through +500. recovery_media.py makes the gallery, video and figures. Quarter led on food before 23 of 25 visits and had no five-point drops. Slow gained food hits immediately after all 25 visits. Split’s average immediate change was −5.66 points and its final drop to 44.24% had reversed by +2k. Recovery combines decay and further training. Rate and update rule differ between the two models.

## vm-00258 · A million letter ticks at quarter rate without Discs replay

[vm-00258](../00258-no-replay/README.md) · [Plan](../tasks/00273-no-replay.md) · [Makefile](../00258-no-replay/Makefile). The experiment found that quarter-rate AdamW alone lost food accuracy from 55.91% to 28.37% over one million letter ticks. With replay at the same rate the score was 59.52%. The two endpoints differed by only three correct letter cells out of 14,336.

balance_train.py runs QuarterLong without a Discs tape or slow component. Its first 240k ticks reproduce vm-00249. no_replay_scores.py pairs every 40k reading with vm-00257 Quarter before the matching reminder and tracks shared endpoint hits. no_replay_check.py independently checks the traces and decisions, no_replay_verify.py restarts each nonterminal save, and no_replay_media.py makes the figures, video and gallery. The first measured five-point replay lead was at 200k. Food fell below the protection floor without replay at 520k. Replay led by 26.30 points in the last five readings and kept 967 original hits versus 496 without replay. Compare by A exposure. The 1M replay endpoint includes 24k additional stored ticks.

## vm-00259 · One stored Discs episode every 40,000 letter ticks

[vm-00259](../00259-half-replay/README.md) · [Plan](../tasks/00274-half-replay.md) · [Makefile](../00259-half-replay/Makefile). The experiment found that one stored Discs episode every 40,000 letter ticks kept food accuracy at 57.42% after a million letter ticks. Two episodes reached 59.52% and no replay reached 28.37%. The final gap of 2.10 points narrowly exceeded the two-point allowance. All three models reached about 89.3% on letters.

revisit_train.py adds HalfReplay, keeping the first episode of each vm-00257 pair and stopping before visit 25. Clock time for reading j is 40,000j plus 500 times (j − 1) for j from 1 through 25. Compare by letter exposure. The endpoint uses 12k extra stored ticks, or 11,256 updates. revisit_verify.py now reads visits of either length. half_replay_verify.py also checks the first new letter episode after each visit. half_replay_scores.py pairs each reading with both controls, half_replay_check.py independently verifies the trajectory and decisions, and half_replay_media.py renders the charts, video and gallery. The late food mean was 56.99%, 1.74 points below two episodes. One episode kept 941 original hits versus 496 without reminders and 967 with two. Using only the first episode changes the sample as well as the number of updates.

## vm-00260 · One shift update per eight substitution updates

[vm-00260](../00260-eighth/README.md) · [Plan](../tasks/00275-eighth.md) · [Makefile](../00260-eighth/Makefile). The experiment raised joint accuracy on the two conflicting letter rules at 24k from 8.37% to 37.00% by replaying one old shift update per eight substitution updates. Substitutions scored 88.87% and food scored 51.86%. The trial stopped at 24k.

joint_train.py reuses the vm-00253 optimizer and stored episode order, changing the replay stride in revisit_train.py. The trial checks the fork and 500, 3k, 6k, 12k and 24k new D ticks. Reaching 60% joint, 80% D and 45% food together earns a 48k check. Confirmation requires both 24k and 48k passes. joint_scores.py reads the +7 and +8 pixels, joint_check.py audits the training trace and scores on CPU, and joint_media.py shows both histories and their forecasts. The first 12k stayed below 2% joint accuracy. The rise by 24k argues against stopping early on that signal.

## vm-00261 · One shift update per four substitution updates

[vm-00261](../00261-fourth/README.md) · [Plan](../tasks/00276-fourth.md) · [Makefile](../00261-fourth/Makefile). The experiment met the conflicting letter-rule goal with one old shift update per four substitution updates. Joint accuracy reached 61.56% at 24k and 74.93% at 48k. Substitution and food accuracy stayed above 80% and 45% at both checks. The initial shift collapse remains.

joint_train.py with --stride 4, quarter-rate AdamW and no Discs reminders added 5,628 replay updates to 22,512 new updates by 24k. Use the same order as vm-00253 and extend the draw without replacement for confirmation. Joint accuracy rose from 7.81% at 12k to 61.56% at 24k. At 48k the 10,003 joint hits out of 13,349, 12,610 D hits out of 14,336 and 972 food hits out of 2,048 all cleared the targets. This was recovery on one seed. Initial shift accuracy collapsed despite replay.

## vm-00262 · Rehearsing a frozen predictor’s latent continuations

[vm-00262](../00262-dream/README.md) · [Plan](../tasks/00277-dream.md) · [Makefile](../00262-dream/Makefile). The experiment tested latent rollouts from a frozen predictor with no stored old episodes. Joint accuracy reached only 0.67% at 24k. The student learned D and retained food localization.

dream_train.py --method latent predicts four blocks from a current D cue for each of 5,628 rehearsal updates. Its frozen teacher adds 10.30 MiB of parameters and 22,512 block predictions. dream_exam.py evaluates the student in a separate process, dream_check.py checks training and recounts the open tests, and joint_media.py displays the first synthetic sequence. A fell to 6.72%. Blurred teacher outputs or the difference between synthetic and observed inputs may matter. The experiment did not identify a cause.

## vm-00263 · Rehearsal from current image patches and inferred motion

[vm-00263](../00263-fragments/README.md) · [Plan](../tasks/00278-fragments.md) · [Makefile](../00263-fragments/Makefile). The experiment met the joint goal without stored episodes by using a frozen predictor to rearrange current patches. Joint accuracy reached 86.16% at 24k and 85.99% at 48k. The student recovered from early forgetting. The worlds share their objects and timing.

dream_train.py --method fragments infers the display period and a separate nearest-source match per predicted patch from the first 24 visible D frames. All 96 episodes yielded the same spatial shift. The student gets sharp pixel and latent targets from synthesized windows. The teacher adds 10.30 MiB of weights and 48 calls by 24k. It needs no A episode log or old simulator. The separate dream_check.py audit recomputes the inferred maps, first sample and open counts. The first simultaneous pass came at 12k. At 48k, joint, D and food reached 85.99%, 87.97% and 51.22%. Joint accuracy at the first frame of a new grid was 4.93%. The procedure assumes regular changes and the availability of the needed patches in the present stream.

## vm-00264 · Ordered context and feedback

[vm-00264](../00264-routing/README.md) · [Plan](../tasks/00279-routing.md) · [Makefile](../00264-routing/Makefile). The experiment examined the frozen vm-00263 forecasts. At the first frame of a new grid the two simultaneous outputs reached 4.93% joint accuracy at +7 and 51.18% at +8 on the same targets. A directed match between earlier clips separated all letter conflicts. Its raw patch version transferred poorly to Discs.

routing_probe.py reads existing frozen forecasts and extracts ordered patch matches from earlier stable clips. routing_display.py produces the interactive example and horizon comparison. All 28,672 earlier code matches agreed with pixels. D admits the same within-grid transport as A because each letter occurs once and substitution permutes the alphabet. This cannot establish world recognition or use of the map by the student. See [circuit evidence and a causal controller design](ordered-context.md) for how to test branch priming separately from timing and protection against forgetting.

## vm-00265 · Timing, ordered history, predictive feedback and restricted updates

[vm-00265](../00265-priming/README.md) · [Plan](../tasks/00280-priming.md) · [Makefile](../00265-priming/Makefile). The experiment tested four proposed changes to the vm-00263 output. An ordered history of differences solved the fixed-delay recall test (4,096 of 4,096 paired cells). A clock alone got two. Predictive feedback added no benefit on this test. Restricting updates to the same two branches did not improve retention.

priming_cache.py freezes the vm-00263 trunk. priming_model.py supplies four corrections with optional clock, lagged changes, correspondence and bounded feedback. priming_train.py uses per-branch Adam clocks and a shared trainable output projection in the D-only stage. priming_eval.py exchanges or erases readiness and restores original gains on adapted weights. priming_scores.py, priming_tables.py and priming_audit.py check open results. Switching a calibrated router to equal contributions dropped fixed-delay recall from 100% to 2.91% before training. Restoring the route before training recovered all of it. Learned routing with all updates and with masking both reached 86.32% joint after D-only adaptation. Both learned policies retained perfect order scores. The mask selected branches 0 and 1 on every update. This one-seed test keeps most weights frozen and D is already familiar.

## vm-00266 · Compressed memory, branch competition and interference

[vm-00266](../00266-loop/README.md) · [Plan](../tasks/00281-loop.md) · [Makefile](../00266-loop/Makefile). The experiment found that 32 recurrent values per location remembered cue order across 64 distractor frames. After learning the reverse rule alone, all three models lost nearly all old-rule accuracy. Restoring the original branch weights used for mixing recovered joint A/D from 55.77% to 84.68% for the fatigue model, with no recovery of the old delayed rule.

loop_data.py renders matched orders and a visible marker. loop_model.py adds a per-location GRU and four residual branches. loop_train.py carries Adam across the switch and pauses unused branch clocks. loop_eval.py restores original mixing weights per example. loop_scores.py, loop_audit.py and loop_checks.py count exact pairs, verify the forks and distinguish a reversed answer from identical answers. Truncating the state to six clips removed all long-delay credit. Budget used the same two branches throughout N-only training. Fatigue lowered first-choice dominance but still allocated about 96.5% of the weight to two branches after calibration. All three models lost R, the earlier order task fell below 3% and food fell below 40% by 24k. These are shuffled supervised windows on a single seed with a frozen backbone and a trainable change to its last projection during adaptation.

## vm-00267 · Isolating a spare correction branch

[vm-00267](../00267-reserve/README.md) · [Plan](../tasks/00282-reserve.md) · [Makefile](../00267-reserve/Makefile). The experiment kept every scored pixel on the old tasks unchanged by freezing the existing predictor and training one idle branch. A visual key picked the right path for all 6,400 open histories after recruitment. The branch learned only 1.36% of new paired cells by 24k. Linear decoding of the new answer from frozen memory fell from 99.70% immediately after the cues to 23.56% after the distractors.

reserve_model.py takes one idle branch and discovers a repeated visual code at a single opportunity when prediction error rises. reserve_train.py updates only that slot with its inherited Adam state, and reserve_eval.py compares a known marker with the learned choice on the same training run. reserve_audit.py and reserve_checks.py verify old pixels, clocks, routing and forecast archives. reserve_probe.py fits separate linear probes to the frozen state after the cues and after the gap. Paired accuracy on N dropped from 99.70% to 23.56% between those measurements. The new readout gave the same letter on both orders in 12,017 of 12,288 cells. This synthetic single-seed task has an unchanging marker and a known switch. The result motivates testing how that marker initializes the recurrent state.

## vm-00268 · Familiar post-marker state for a new rule

[vm-00268](../00268-reset/README.md) · [Plan](../tasks/00283-reset.md) · [Makefile](../00268-reset/Makefile). The experiment trained one spare branch with a saved familiar recurrent state immediately after the new marker. Both rules passed on 12,286 of 12,288 paired cells at 3k and all cells at 6k, 12k and 24k. Every scored pixel on earlier tasks stayed unchanged. The selector learned to recognize the new marker, while the choice of familiar state was explicit.

reset_model.py saves one 16 by 32 GRU state from the first R training clip, before the cues. On a learned opening match it substitutes that state and processes the real cues and distractors. reset_train.py repeats vm-00267 with only this change. reset_eval.py compares both branches with the state replacement on and off. reset_probe.py measures how well a linear classifier reads cue order. reset_audit.py and reset_checks.py check the unmodified paths, old forecasts and starting state. Paired N decoding from the final state rose from 23.56% to 100%. The spare branch needed the same state at training and evaluation. The fixed marker, known switch and hand-picked state limit the conclusion.

## vm-00269 · Learning or retrieving the post-marker state

[vm-00269](../00269-start/README.md) · [Plan](../tasks/00284-start.md) · [Makefile](../00269-start/Makefile). The experiment learned 512 starting values from new prediction errors alone. Both rules reached 99.98% joint at 3k and 100% at 6k, 12k and 24k with old forecasts unchanged. Retrieval helped earlier, but the winning entry was also the only repeated opening. A fixed zero state reached 66.00% at 24k.

start_model.py differentiates through the frozen GRU into a shared starting array. start_bank.py reconstructs 89 candidate states from the first 128 calibration histories and matches their post-opening context to the first four new histories. start_train.py trains the same spare branch for three starting conditions, start_eval.py crosses each successful method with zero at inference and start_probe.py measures order decoding. start_audit.py and start_checks.py verify control parity, the selected state, the learned state optimizer, all forecasts and earlier tasks. Learned and Retrieved both first passed at 3k. The retrieved R opening occurred 40 times while every other entry occurred once. This synthetic one-switch test does not distinguish similarity from frequency.

## vm-00270 · Recognizing returning rules after unannounced switches

[vm-00270](../00270-stream/README.md) · [Plan](../tasks/00285-stream.md) · [Makefile](../00270-stream/Makefile). The experiment recruited two branches after four missed predictions each and reused the right one immediately on all 18 returns. With visible openings and a trainable state starting at zero, joint accuracy across three rules reached 99.92% at 6,000 total windows. Retrieval helped one rule and slowed the other. Both learners reached 100% by 24,000 and held it through 63,000.

stream_data.py constructs 63,000 interleaved episodes. stream_cache.py caches frozen features. stream_model.py checks four consecutive unmatched predictions for error and a consistent opening. stream_train.py resumes a branch with its unfinished batch and optimizer. stream_bank.py keeps the first observation of each distinct opening. stream_eval.py and stream_scores.py test all six cue-order answers per cell, while stream_live.py measures the actual pre-update forecasts. stream_audit.py, stream_checks.py and stream_returns.py verify routing, state isolation and return accuracy. The two idle readouts filled after windows 636 and 1,430. All 4,864 earlier histories retained their scored pixels. Opening recognition is sufficient here. An unmarked change behind a matched opening remains invisible to this recruitment rule.

## vm-00271 · Predicting through a hidden rule change

[vm-00271](../00271-hidden/README.md) · [Plan](../tasks/00286-hidden.md) · [Makefile](../00271-hidden/Makefile). The experiment recovered the right prediction path after one error on all 14 hidden switches following recruitment. On the last 11, the first prediction got 0/16 letters and the second 16/16, before any weight update. With identical openings the held-out joint score reached 96.875% including transition costs. The same weights with a fixed opening selector scored 0%.

hidden_data.py changes only the first four N frames. stream_cache.py accepts alternate generators and input identities. hidden_model.py persists a choice per key, checks the other path on high error and lets the spare train if neither fits. hidden_train.py applies this to live predictions before assigning batches. hidden_eval.py interleaves matched held-out histories. hidden_live.py and hidden_scores.py separate first and later errors. hidden_audit.py and hidden_checks.py verify predictions, queues, masks and clocks. The fixed and revisable selectors share checkpoints. No false switches occurred after 6k, but early comparisons between two poor candidates caused 77 changes away from the intended path. A mean over four observations can cross a real change, as happened at window 634.

## vm-00272 · Confirming a switch under unreliable feedback

[vm-00272](../00272-confirm/README.md) · [Plan](../tasks/00287-confirm.md) · [Makefile](../00272-confirm/Makefile). The experiment prevented all 325 false switches caused by isolated misleading outcomes by requiring two consecutive wins on the same opening. Each of 11 real changes took one extra prediction to recover. Live errors on the two conflicting rules fell from 5,378 to 354 after 6k. Both policies made identical learning assignments and learned identical weights.

confirm_data.py swaps the m/n outcomes on isolated windows and separately records clean truth. confirm_model.py tracks wins independently per visual key. confirm_train.py retains immediate assignment of training examples. confirm_eval.py and confirm_scores.py compare clean and corrupted feedback from the same checkpoints. confirm_live.py records the cost on the next clean window and the first two after true changes. confirm_audit.py and confirm_checks.py check assignment, streaks, parity through 6k, forecasts and optimizer integrity. Individual errors separate one from two misses inside the same cue pair. The study does not test consecutive misleading outcomes.
