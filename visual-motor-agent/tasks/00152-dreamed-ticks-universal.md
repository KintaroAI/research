# Task 00152: The Loss on Dreamed Ticks in the Universal Model (experiment vm-00139)

**Date:** 2026-11-29
**Status:** Complete (2026-11-30), pending tag `exp/vm-00139` (the owner's word of 2026-11-29: "lets do #2 yes - lets for same loos in the universal model")

## Context

vm-00138 (task 00151) put a loss on dreamed ticks 2 to 8 into the code model's training. On two seeds the food disc is held in most dreams for 9 ticks where it was 5 or 6 (a ruler through the last two frames: 10), and its heading error fell by about two fifths, on discs the lives have never seen. A control without the gradient through the dream took a part of that gain: three quarters of the heading's on seed 1, .38 on seed 2's one run.

The universal model's dream passes through a decoding of pixels and carries no gradient, so what it can have is the control's form. It already has such a training, self-forcing (task 00039, vm-00121). On the disc world's exam that gained nothing over six seeds (seed 1 alone gained), and with up to 7 dreamed steps it harmed.

vm-00138's report named what differs between the two:

| | The code model's control (vm-00138) | Self-forcing in the universal model (vm-00121) |
|---|---|---|
| Windows with dreamed ticks | every window of a learning step | 2 of the 7 replayed windows |
| How the dreamed ticks are learned | beside the real ones: every window also gives the usual loss on all its real frames | in their place: the 2 windows get dreamed inputs at their last steps |
| Dreamed ticks | 2 to 8, always | 1 to 3 steps (drawn); up to 7 harmed |
| Real frames before the dream | 24 | 5 to 7 (with up to 7 dreamed steps: 1 to 7) |
| What is fed back | the predicted code as it is | pixels decoded with `pair` after 2 passes a frame |

With up to 7 dreamed steps in a window of 8 a dream can start from a single real frame, which does not show where a disc is going. That is my guess for why it harmed, and why "real frames enough before the dreamed ones" is part of the transfer.

I proposed this step and the owner took it: "The same loss in the universal model: dreamed steps in every replayed window, learned beside the real ones, with enough real frames before them."

## The change (`dev/lifetime.py`, `dev/online.py`; the universal model on the GPU)

Two options for self-forcing; with both at 0 (the default) nothing changes.

- **`online.sf_beside = 1`:** the windows that get dreamed steps are copies added to the update. Every window of the usual batch (the newest and the 7 replayed) keeps its real inputs; `sf_windows` of the replayed ones are added a second time, and the copies get the dreamed inputs at their last steps. The targets are the real frames, as before. With `sf_windows = 7` an update has 15 windows.
- **`online.sf_fixed = 1`:** every dreamed window gets exactly `sf_steps` dreamed steps (default: a number drawn from 1 to `sf_steps`).
- **Refused when a life starts:** either option without `sf_windows`; `sf_steps` outside 1 to the window less 1; `sf_beside` with the options that give the update other inputs (the mix, a blind frame, a clock, noise, delays, panels, learnable tokens, fast weights, a carried state).
- The dream of a training step is unchanged (`online.dream_inputs`: each dreamed step's frame from 2 passes starting at the frame before, decoded with `pair`; no gradient).

**A longer window needs no new code:** `--set model.ctx=16`. A window of 16 ticks is 1,392 tokens (87 a tick).

**A known side effect:** a copy's real steps give the same loss as the window it copies, so the replayed windows' real steps count twice beside the newest window's. A loss on the dreamed steps alone would need a mask the model does not have (its step mask also hides a step from the others). With 7 copies of 16 steps, 8 of them dreamed, the dreamed steps are 56 of 240 step-losses of an update (.23); in the code model dreamed ticks 2 to 8 were 7 of 38 (.18).

## What is run

The disc world (`configs/W1_discs.json`: the one watching transformer), 60,000 ticks, seeds 1 and 2, one run each. Seed 2 from the start: in vm-00121 seed 1 was the only seed of six where dreamed steps gained on the exam.

| Arm | Window | Windows with dreamed steps | Dreamed steps | Lives |
|---|---|---|---|---|
| OD (vm-00120, on disk) | 8 | none | – | seeds 1, 2 (seed 1 twice) |
| SD3 (vm-00121, on disk) | 8 | 2 of the 7 replayed, in place | 1 to 3 | seeds 1, 2 (seed 1 twice) |
| U3 | 8 | all 7 replayed, as copies beside | 1 to 3 | seeds 1, 2 |
| P16 | 16 | none | – | seeds 1, 2 |
| U8 | 16 | all 7 replayed, as copies beside | 8, always (8 real ticks before them) | seeds 1, 2 |

- **U8 is the transfer:** every replayed window, beside, dreamed ticks to the eighth, 8 real ticks before them.
- **P16 is its baseline:** the longer window alone.
- **U3 (mine) is the cheap form** in the default window: what "every window" and "beside" do without the depth. If it gains as much, the default model can have it at a quarter of the cost.

**Cost, measured on 400 to 3,000 ticks before the lives:** a plain life alone on the RTX 4090 runs 54 ticks a second with the window of 8 and 21 with 16. U3 runs 7.7 a second (RTX 3090), U8 2.3 (RTX 4090). So U8 needs about 7 hours a life on the RTX 4090, U3 about 2, P16 under an hour. (Found when the lives began: on the RTX 3090 U8 runs 1.3 ticks a second, about 13 hours.)

**Where they run:** U8 of seed 1 on the RTX 4090 and of seed 2 on the RTX 3090; the four short lives beside U8 on the RTX 4090, P16 first, then U3.

## How it is seen

`wm_measures.py` with `pair`, on the RTX 4090:
- the exam's working set: the regular part, the course, the drift part and its warm-ups (vm-00137), the dream of 200 ticks;
- each life's own world after its end on 64 starts (the regular part, the course, the drift part);
- the drift part for vm-00120's OD and vm-00121's SD3 of seed 2 (seed 1's were scored in vm-00137).

## Readings, set before the results

One run a seed. Two runs of one life of the universal model differ by up to .058 of the food's heading error on the exam, .119 of the share held on its course and .149 of the heading on a life's own world (vm-00137); by up to .06 of the food held at tick 8 (vm-00122).

*Corrected 2026-11-30: that sentence was not exact. .058 and .119 are vm-00137's largest differences over six lives run twice, four of them the code model's. The universal model's own two pairs of runs (OD and SD3 of seed 1) differ by .021 and .033 of the food's heading and by up to .095 of the share held on its course; .149 on a life's own world is theirs. The readings below were held as set (.058).*

On seed 1 the baselines are known: OD's food is off its heading by .391 and .370 px a tick (two runs) and held in most dreams for 5 ticks; SD3's .297 and .329, held for 7. Seed 2's, scored on 2026-11-30 before any new life ended: OD's .459, held for 4 ticks; SD3's .508, held for 4 (next-frame skill on the exam .199 and .218, where seed 1 has .355 and .461).

- **A gain:** the food's heading error on the exam lower than the baseline's of the same seed and window by more than .058 (U3 against OD, U8 against P16), on both seeds, and the food held in most dreams for at least a tick longer.
- **As in the code model:** the heading at .22 px a tick or below and the food held for 8 ticks or more, on both seeds.
- **Guards:** a food disc on its course still found at dreamed tick 8 in .93 or more of the cases (with up to 7 dreamed steps vm-00121's food dissolved: not found in .357 of the dreams); next-frame skill on the exam not more than .02 below the baseline's.
- **The longer window alone (P16 against OD):** vm-00137 found a longer history unused. If P16 is better than OD by more than the yardsticks, U8 is read against P16 only.
- **Seed 1 against seed 2:** a gain on seed 1 alone is what vm-00121 showed already and is not a transfer.

**My expectations (written 2026-11-29, before any life):**
- U3: a gain on seed 1 of about SD3's size or a little more (the heading at .28 to .32), little or none on seed 2.
- U8: a gain on both seeds, smaller than the code model's (the heading .26 to .32 where P16 has about .37), the food held for 6 or 7 ticks. I give it about even odds; the risk is that pixels decoded after 2 passes blur, and 7 steps of that teach the model to dissolve a disc, as with vm-00121's 7 steps.
- P16 as OD (within the yardsticks), a little better at the next frame.
- The first dreamed tick falls further behind with dreamed steps, as in the code model.

## What follows

If U8 gains on both seeds: whether U3 does too decides the cost; then the court as a guard and the default watching model. If only seed 1 gains: the universal model's dream in training (2 passes, `pair`) is the suspect, and an exact dream in training or a state that is fed back as it is (the code model's way) is the next question. If nothing gains: the same, and the loss stays the code model's.

## What was done beyond the plan (2026-11-30, mine)

- **Every life scored at 20,000, 40,000 and 50,000 ticks too** (the exam's regular and drift parts; `make ages`), because U8 looked behind at its first checkpoints.
- **The exam dreamed as a training step dreams** (2 decoding passes a frame; a scratch count with `Pieces.max_passes = 2`), because this section's "What follows" named that crude dream as the suspect.
- **The exam's discs set apart by their past** (a scratch count on the drift part's kept arrays with `wm_measures.drift_stats`): one course through the last 8 real ticks, or a turn or a push inside them.
- **vm-00138's scratch count of the long dreams** (patches like a food disc and like a poison disc).
- **The universal model's own two runs of seed 1 side by side** (OD and SD3 with the first 60,000 ticks of vm-00122's lives), as this model's yardstick.
- **An independent reading of the report** before it was finished (one reviewer, two rounds): it found my first account of where the food loses too strong; the split was then counted again at every checkpoint, on the lives' own world, by the middle disc and against the exam's own sampling noise (`exp_00139/scratch/past139.py`), and the report reworded.

## Results (2026-11-30; `00139-dreamed-ticks-universal/README.md`)

Seeds 1 and 2, one run a life: a look. Every number at 60,000 ticks, on the exam unless named, U8 against its baseline P16, U3 against OD, seed 1 then seed 2.

- **The transfer did not come.** U8's food is off its heading by .328 px a tick against .295 and by .454 against .423 (a gain was lower by more than .058 on both seeds), held in most dreams for 7 ticks against 7 and for 4 against 5 (a ruler 10).
- **The next frame pays, and its guard is broken:** next-frame skill .353 against .466; on seed 2 .161 against .192 (it had been .023 above at 50,000 ticks).
- **At 60,000 ticks the poison is ahead on both seeds:** held for 10 ticks against 8 and for 8 against 7 (the ruler 13), at dreamed tick 8 in .660 of the dreams against .502 and in .549 against .443. On seed 1 that lead is the last 10,000 ticks'.
- **Where the food loses (scratch counts; a lead, not settled):** on both seeds and at every checkpoint the food's first dreamed tick after a turn inside the last 8 real ticks is further to the side than the baseline's (.504 and .785 px against .319 and .533). On seed 2 the food after a turn is behind in every number, and on a straight flight (late in the life) only in its pace; on seed 1 the first dreamed tick is worse on a straight flight too. Shown only the 8 real ticks its training dream begins from, U8 is ahead of its baseline on both seeds (the heading .224 and .280 against .279 and .432). Four readings are named in the report, none tested.
- **On the lives' own worlds U8 is ahead of its baseline:** the food held for 8 ticks against 6 and 7, the poison for 11 against 9 and for 9 against 8; the next frame pays nothing there.
- **The longer window alone (P16) gains:** on seed 1 the food's heading .295 against .391, held for 7 ticks against 5, next-frame skill .466 against .355; on both seeds the poison (8 ticks against 5, and 7 against 5). Not a longer history at the exam; not separated from twice the replayed ticks an update.
- **The cheap form (U3):** seed 1 as the old self-forcing (the heading .282 against .391, 7 ticks against 5); seed 2 short of the line by .003 (.404 against .459, 5 ticks against 4) with next-frame skill .304 against .199, where SD3 has .508 and 4 ticks. Not separated from the doubled weight of the replayed windows.
- **The crude dream of training does not show as the reason at the end of the lives:** the exam dreamed with 2 passes a frame is nearly the settled dream (U8 on seed 1: the heading .318 against .328). Earlier in a life it was not tested.
- **No life is as in the code model:** the finest food headings are .282 and .404 (U3), the longest reach 7 and 5 ticks.
- **Cost:** a U8 life took 11.3 and 13.4 hours (alone on the RTX 4090 2.3 ticks a second against the baseline's 21), a P16 life 2.4, a U3 life 4.6 and 4.7.
- **My expectations:** right for U3 on seed 1; wrong for U8 (even odds given), for P16 ("as OD") and for the first dreamed tick falling further behind with 1 to 3 dreamed steps (it is nearer).
- **Next, for the owner's word:** the dream fed back as the model predicts it (the predicted chances in place of decoded pixels), first without and then with the gradient through it; meanwhile a second run of P16 a seed (the missing yardstick), the window of 16 with its copies and no dreamed step, and the window of 8 with twice the batch.

Checks: the numbers the report quotes counted again from the scored files (144 checks, none failed); the whole dev suite 2,289 passed, 34 skipped.

