# vm-00266 · Memory across changing delays

**Complete · 2026-12-21.** Source `exp/vm-00266` · [Plan](../tasks/00281-loop.md) · [Circuit hypothesis](../notes/ordered-context.md) · [Makefile](Makefile)

**A small recurrent state remembered cue order across 64 intervening frames. Learning the reverse rule then broke the original skill in all three models.** With 24 or more intervening frames the four-branch Memory model got 8,191 of 8,192 paired cells right. Resetting memory at the start of the last 24 frames reduced that to zero. After 24,000 windows of the new rule alone, each model solved at least 99.91% of new paired cells and at most one old paired cell out of 12,288.

**Restoring the old routing weights recovered a different skill.** In the fatigue model, joint A/D accuracy rebounded from 55.77% to 84.68% with no retraining. The old delayed rule remained at zero. The routing change explains much of the A/D loss in that model. The separate failure on the delayed rule points to changes elsewhere in the predictor.

[Watch the same inputs before and after learning](/home/user/data/research/visual-motor-agent/exp_00266/videos/forecast.mp4) · [Chart](/home/user/data/research/visual-motor-agent/exp_00266/images/accuracy.png) · [Exact counts](/home/user/data/research/visual-motor-agent/exp_00266/summary.json) · [Branch activity](/home/user/data/research/visual-motor-agent/exp_00266/routes.json)

![Accuracy by delay and learning curves for three recurrent models](images/accuracy.png)

## 1. Can a compressed state remember an ordered relation?

The earlier [vm-00265](../00265-priming/README.md) could recover the first page by storing all five signed changes and the last page. Here each episode opens with a visible marker. Two pages of cues follow, then a variable number of unrelated pages. Each page lasts four frames. The model predicts the next eight frames together. Scoring reads the rendered seventh frame.

At each of 16 positions the second cue is one step forward or backward from the first on a ring of a, b, c and d. Familiar rule R opens with e and calls for m on a forward step and n on a backward step. Novel rule N opens with f and reverses those answers. Neither answer glyph appears in the history. The two orders share the marker and all distractors. N uses the same held-out cues and distractors as R. The model gets pixels and timing derived from the observed frames. It receives no rule ID, answer key or cue boundary flags.

Each number below is the percentage of cells correct in **both orders** of a held-out pair. Each gap has 128 pairs of 16 cells, giving 2,048 paired cells per gap and 12,288 overall. Training stopped at 32 distractor frames. The 48- and 64-frame gaps test generalization.

| Model | 12 frames | 16 | 24 | 32 | 48 | 64 | All R |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Delay | 100.00 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 33.33 |
| Memory | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 99.95 | 99.99 |
| Memory short | 100.00 | 22.36 | 0.00 | 0.00 | 0.00 | 0.00 | 20.39 |
| Memory swap | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Budget | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| Fatigue | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| Fatigue off | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |

**Memory passes the planned ten-point test.** Delay sees the final six clips, just like the Transformer. At gaps of 24 frames and longer both cues are gone. The two inputs to that model are identical, so zero is the maximum possible paired score. Memory processes the entire episode with 32 recurrent values per position. Its only R error fell at 64 frames, giving 2,047 of 2,048 there. The result demonstrates useful compression across a longer history. Comparing with Delay also changes accessible history, parameter count and computation.

Memory short resets the same model six clips before the prediction. This also removes the opening marker at the 16-frame gap, where both cues remain visible. Memory swap exchanges only the final state passed directly to the readout between opposite orders, leaving each example's own routing weights in place. This produced exactly the reversed answers on all 12,288 R paired cells. The two interventions show that the direct memory path matters. They do not identify the contents of individual state dimensions.

### What else changed during calibration?

A shifts letters one position right in reading order and D substitutes them in place. Each uses 14,336 cells. Joint requires both correct on the 13,349 conflicts. Age zero is the first frame after a change, with 1,907 conflicts sharing a target at +7 and +8. Other covers the other 11,442 at +7. O is the earlier fixed-delay first-page recall task with 4,096 paired cells. Food measures how often the model located the Discs food within two pixels at +8 on 2,048 targets. Scores are percentages.

| Model | A | D | Joint | Age 0 +7 | Age 0 +8 | Other | O | Food |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 88.32 | 87.97 | 85.99 | 4.93 | 51.18 | 99.50 | 0.00 | 51.22 |
| Delay | 88.50 | 88.19 | 86.06 | 5.35 | 51.55 | 99.51 | 100.00 | 46.88 |
| Memory | 88.41 | 88.30 | 86.10 | 5.77 | 51.86 | 99.49 | 100.00 | 49.12 |
| Budget | 88.56 | 88.27 | 86.10 | 5.61 | 52.18 | 99.52 | 99.56 | 47.07 |
| Fatigue | 88.50 | 88.15 | 86.06 | 5.30 | 51.49 | 99.52 | 100.00 | 43.65 |
| Fatigue off | 88.50 | 88.16 | 86.07 | 5.35 | 51.60 | 99.52 | 100.00 | 43.75 |

Memory matched Delay on O and gained 2.25 points on food, though food stayed below the original 51.22%. Age zero at +7 remained hard. The initial memory result therefore leaves a separate timing problem.

## 2. Does activity-dependent competition spread the work?

Budget scores all four branches, selects the two highest spatially averaged scores per example and executes just those two corrections. Each location mixes that pair by softmax. Fatigue adds a penalty from earlier clips in the same episode. It estimates which branches would have contributed on each earlier clip without running their readouts. The running usage is 0.65 times its previous value plus 0.35 times the spatial mean of these votes. The next score is a bounded learned logit minus four times this usage. The penalty carries no gradient and resets at episode boundaries. Fatigue off disables the penalty only for evaluation of the calibrated weights.

First is the fraction of the 6,400 held-out windows where the branch had the largest mean contribution. Used counts nonzero contributions. Mass is the mean share of the correction weights. Entries are percentages in branch order 0 through 3. Used sums to 200% or 400%. These are activity statistics, with no inference speed or energy estimate.

| Model | First | Used | Mass |
| --- | --- | --- | --- |
| Memory | 39.12 / 0.00 / 0.00 / 60.88 | 100.00 / 100.00 / 100.00 / 100.00 | 33.02 / 24.52 / 9.85 / 32.61 |
| Budget | 0.00 / 100.00 / 0.00 / 0.00 | 0.00 / 100.00 / 100.00 / 0.00 | 0.00 / 53.41 / 46.59 / 0.00 |
| Fatigue | 0.34 / 0.19 / 40.00 / 59.47 | 3.50 / 4.00 / 94.17 / 98.33 | 1.48 / 1.99 / 48.17 / 48.36 |
| Fatigue off | 0.00 / 0.00 / 40.08 / 59.92 | 0.00 / 0.00 / 100.00 / 100.00 | 0.00 / 0.00 / 49.84 / 50.16 |
| Memory 24k | 100.00 / 0.00 / 0.00 / 0.00 | 100.00 / 100.00 / 100.00 / 100.00 | 34.69 / 27.37 / 9.29 / 28.65 |
| Budget 24k | 0.00 / 100.00 / 0.00 / 0.00 | 0.00 / 100.00 / 100.00 / 0.00 | 0.00 / 51.03 / 48.97 / 0.00 |
| Fatigue 24k | 0.00 / 0.00 / 80.00 / 20.00 | 44.17 / 19.44 / 100.00 / 36.39 | 21.26 / 9.14 / 53.32 / 16.29 |

The largest first-choice share fell from 100% with Budget to 59.47% with Fatigue after calibration. R held at 100% and joint A/D changed by less than 0.05 points. **Fatigue failed the broader accuracy check.** Food fell 3.42 points, exceeding the two-point tolerance. Branches 2 and 3 still took about 96.5% of the mass. On R alone, Fatigue used this same pair every time and branch 2 came first in 97.33% of windows. Turning off the penalty after calibration left the largest pooled share at 59.92%. The comparison supports a change during training and gives little evidence for balanced specialization at prediction time.

One batch can use more than two branches across examples. The counts below give optimizer steps with at least one contributing example. Idle branches keep their weights, both moments and step counters. The first-choice percentages here cover the training stream as weights change.

| Model | Stage | First | Steps 0 | Steps 1 | Steps 2 | Steps 3 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Memory | calibrate | 21.95 / 0.00 / 0.26 / 77.79 | 5,250 | 5,250 | 5,250 | 5,250 |
| Memory | continue | 90.75 / 0.00 / 0.00 / 9.25 | 6,000 | 6,000 | 6,000 | 6,000 |
| Budget | calibrate | 0.00 / 97.36 / 2.64 / 0.00 | 2 | 5,250 | 5,250 | 2 |
| Budget | continue | 0.00 / 99.73 / 0.27 / 0.00 | 0 | 6,000 | 6,000 | 0 |
| Fatigue | calibrate | 0.15 / 0.68 / 13.31 / 85.85 | 358 | 528 | 5,247 | 5,248 |
| Fatigue | continue | 0.03 / 0.29 / 89.91 / 9.78 | 2,436 | 3,271 | 6,000 | 5,024 |

## 3. Which old skills survive the switch?

Each model continued from its own calibration checkpoint and Adam state on the same shuffled set of 24,000 N-only windows without replay. The visible f marker and its reversed rule were new in this task. Both marker glyphs also occur as ordinary letters in the earlier tasks. The **Both** column measures the percentage of cells that passed **all four** combinations of marker and order. Restored rows use each open example's full calibration-time mixture weights at all 16 positions while retaining the adapted recurrent features, branch parameters and shared output projection.

| At 24k | R | N | Both | A/D joint | O | Food |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Memory | 0.01 | 100.00 | 0.01 | 74.85 | 2.88 | 38.04 |
| Memory restored | 0.00 | 100.00 | 0.00 | 76.19 | 2.71 | 40.09 |
| Budget | 0.00 | 100.00 | 0.00 | 85.44 | 2.47 | 39.26 |
| Budget restored | 0.00 | 100.00 | 0.00 | 85.43 | 2.71 | 38.48 |
| Fatigue | 0.00 | 99.91 | 0.00 | 55.77 | 1.71 | 39.11 |
| Fatigue restored | 0.00 | 84.59 | 0.00 | 84.68 | 7.96 | 39.36 |

**At 24k, when all three had learned N, none gained five points of R at comparable N accuracy.** Memory and Budget reached 100% on N by 6k. Fatigue was still at 2.21% then, so its 15.54% R score at 6k cannot establish protection. All three ended below 40% on food. Budget preserved A/D best at 85.44% while using the same two branches throughout adaptation. Losing R and O despite strong A/D makes it risky to use one old skill as a proxy for all memory.

**What errors replaced R?** As an extra check after scoring, we decoded the two cue orders separately on the old marker. At 24k the two predictions were the same glyph in 12,258 of 12,288 cells for Memory, all 12,288 for Budget and 12,287 for Fatigue. Budget answered m in all 24,576 individual cells. Fatigue answered n in 24,575 and blank once. Memory answered n in 24,504, o in 71 and m once. No model gave the exact reversed pair in any cell on R with current routing. Each had lost the ability to express the order distinction in that context. The same models still expressed it on N.

**What did restoring routing recover?** The strongest recovery was Fatigue on A/D, up 28.91 points, at a cost of 15.32 points on N. Its O score rose from 1.71% to 7.96%. R stayed at zero in all three restored models. This intervention shows that changing the mixture alone can rescue much of one skill. It cannot distinguish damage to recurrent encoding, branches or the shared projection, or prove that a skill has been erased from the weights. It also relies on saved evaluation-time gains that a deployed model would need to infer.

### All checkpoints

Each row shows scores with the current model. The last three columns repeat the corresponding tests with the original routing weights. The [score file](/home/user/data/research/visual-motor-agent/exp_00266/summary.json) contains per-delay counts and all other restored scores, including the age split.

| Model | N windows | R | N | Both | A | D | Joint | O | Food | R restored | N restored | Joint restored |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Memory | 0 | 99.99 | 0.00 | 0.00 | 88.41 | 88.30 | 86.10 | 100.00 | 49.12 | 99.99 | 0.00 | 86.10 |
| Memory | 500 | 57.46 | 1.52 | 1.07 | 88.63 | 88.80 | 86.21 | 23.34 | 49.17 | 55.75 | 1.86 | 86.28 |
| Memory | 3,000 | 8.90 | 43.82 | 3.55 | 88.33 | 88.36 | 86.18 | 8.74 | 49.22 | 12.27 | 35.25 | 86.25 |
| Memory | 6,000 | 0.00 | 100.00 | 0.00 | 78.85 | 74.54 | 64.89 | 4.32 | 44.68 | 0.01 | 100.00 | 70.72 |
| Memory | 12,000 | 0.00 | 100.00 | 0.00 | 81.16 | 77.53 | 69.55 | 4.05 | 41.36 | 0.00 | 100.00 | 71.59 |
| Memory | 24,000 | 0.01 | 100.00 | 0.01 | 83.62 | 81.03 | 74.85 | 2.88 | 38.04 | 0.00 | 100.00 | 76.19 |
| Budget | 0 | 100.00 | 0.00 | 0.00 | 88.56 | 88.27 | 86.10 | 99.56 | 47.07 | 100.00 | 0.00 | 86.10 |
| Budget | 500 | 46.07 | 1.77 | 0.73 | 88.80 | 88.64 | 86.43 | 3.10 | 47.27 | 47.57 | 2.35 | 86.40 |
| Budget | 3,000 | 4.04 | 81.49 | 0.78 | 88.51 | 88.53 | 86.23 | 1.76 | 42.97 | 4.28 | 79.96 | 86.22 |
| Budget | 6,000 | 0.00 | 100.00 | 0.00 | 88.54 | 88.26 | 86.00 | 1.07 | 41.70 | 0.00 | 100.00 | 86.01 |
| Budget | 12,000 | 0.00 | 100.00 | 0.00 | 88.26 | 87.63 | 85.71 | 1.61 | 40.72 | 0.00 | 100.00 | 85.75 |
| Budget | 24,000 | 0.00 | 100.00 | 0.00 | 88.23 | 87.63 | 85.44 | 2.47 | 39.26 | 0.00 | 100.00 | 85.43 |
| Fatigue | 0 | 100.00 | 0.00 | 0.00 | 88.50 | 88.15 | 86.06 | 100.00 | 43.65 | 100.00 | 0.00 | 86.06 |
| Fatigue | 500 | 27.51 | 1.17 | 0.22 | 88.82 | 88.41 | 86.31 | 9.89 | 42.53 | 23.39 | 1.25 | 86.28 |
| Fatigue | 3,000 | 11.05 | 2.21 | 0.07 | 88.71 | 88.18 | 86.13 | 8.86 | 42.09 | 10.86 | 2.31 | 86.11 |
| Fatigue | 6,000 | 15.54 | 2.21 | 0.20 | 88.73 | 88.34 | 86.18 | 9.96 | 40.92 | 15.54 | 2.18 | 86.16 |
| Fatigue | 12,000 | 4.19 | 97.09 | 4.17 | 73.68 | 73.30 | 57.85 | 3.22 | 38.53 | 2.99 | 79.57 | 86.24 |
| Fatigue | 24,000 | 0.00 | 99.91 | 0.00 | 71.34 | 73.30 | 55.77 | 1.71 | 39.11 | 0.00 | 84.59 | 84.68 |

## Training and limits

We used the seed 1 [vm-00263](../00263-fragments/README.md) Transformer at 48k and frozen [vm-00222 vision](../00222-duration/README.md). Its 24-frame forecast path stayed fixed. Each new model added a correction to the predicted codes for eight frames. The readout combines the frozen forecast, the latest spatial code, the age and interval of observed image changes and the memory features. Delay uses five signed changes scaled by powers of 0.8. It omits the correspondence feature from vm-00265. The recurrent models use a shared GRU with 32 values per location and a +1 retention bias. Memory and Budget carry 512 floats across clips versus 5,120 for the five explicit changes. Fatigue carries four additional usage values. These sizes exclude common inputs, frozen computation, training activations and cached data.

All four branches use a 64-unit hidden layer. There are 177,284 trainable calibration parameters for Delay and 112,868 for each recurrent model. The latter three start with identical parameters. Calibration used 12,000 fresh A, 12,000 D, 6,000 O and 12,000 R windows once each, in the same order for every arm. There were 5,250 updates in batches of eight at 0.0015. The second stage used 6,000 updates in batches of four at 0.0002. It also enabled a shared 12,352-parameter change to the Transformer's last affine projection at 0.0000075. Adam used no weight decay. The loss adds mean squared code and decoded pixel errors.

These are supervised windows with known episode starts. One seed and a synthetic four-letter relation limit the conclusions. The marker perfectly identifies the rule, yet it never varies within either phase of relation training. Nothing forces a model that fits the latest phase to preserve its old mapping. The distractor alphabet is distinct from the cue alphabet. Discs was evaluated without calibration examples. The fixed open recordings were reused, and the closed exam stayed untouched. The circuit design is an engineering hypothesis. This study does not test biological mechanisms.

## Reproduction

[Data](../dev/loop_data.py) · [Frozen features](../dev/loop_cache.py) · [Model and optimizer](../dev/loop_model.py) · [Training](../dev/loop_train.py) · [Evaluation](../dev/loop_eval.py) · [Scoring](../dev/loop_scores.py) · [Independent recount](../dev/loop_audit.py) · [Diagnostic checks](../dev/loop_checks.py) · [Media](../dev/loop_media.py)

Use the project's Python environments and RTX 3090 with the original vm-00222 and vm-00263 checkpoints in the data directory. From this directory, allow about 8 GiB of temporary features plus 1 GiB of results. The movie shows the first open pair at the 24-frame delay with each marker. The audit checks the original scores, data hashes, held-out cues, all paired forecasts, routing controls, optimizer clocks and idle state.

```sh
export OUT="$(mktemp -d)"
export CACHE="$OUT/features"
make test run
```

To repeat the additional error analysis, run from the experiment directory with the same OUT. R and N have opposite answer keys on identical cue pairs, so grading the R predictions with the N key counts exact reversals.

```sh
(cd ../dev && OPENBLAS_NUM_THREADS=1 ./venv/bin/python -B - <<'PYTHON'
from collections import Counter
import os
from pathlib import Path
import numpy as np
from loop_scores import recall
from priming_scores import _read
from world.printed_world import ALPHABET, BLANK
for stem in ("Memory_swap", "Memory_24000", "Budget_24000", "Fatigue_24000"):
    with np.load(Path(os.environ["OUT"])/"pages"/(stem+".npz")) as pages:
        r = pages["R"]
        print(stem, recall(r, r)["counts"]["N"])
        print(Counter("blank" if c == BLANK else ALPHABET[c] for c in _read(r).flat))
PYTHON
)
```

A clean export of `exp/vm-00266` passed 29 tests. The cached inputs, every model and optimizer checkpoint, training traces, 44 forecast archives, scores, routing statistics, chart and video reproduced byte for byte. The CPU audit also passed.

## Next

Start from the calibrated Budget checkpoint. Freeze the recurrent encoder, gate, existing branches and shared projection. Use one of the branches that was idle on the open tests to learn N, keyed by the visible marker for an initial diagnostic. This asks whether the old representation can support a second mapping with complete protection of the first. If it works, replace the supplied selection with a learned decision and measure both rules together. If it fails, test whether the recurrent state still distinguishes the two cue orders under the new marker.
