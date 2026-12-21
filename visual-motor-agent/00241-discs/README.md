# vm-00241 · Can a letter predictor also remember moving Discs?

**Complete · 2026-12-21.** Source `exp/vm-00241` · [Plan](../tasks/00256-discs.md) · [Inputs](../dev/cross_data.py) · [Training](../dev/cross_train.py) · [Forecasts](../dev/cross_eval.py) · [Scoring](../dev/cross_scores.py) · [Audit](../dev/cross_check.py) · [Makefile](Makefile)

**The model learned both worlds, then lost most of its Discs accuracy during a long stretch of letters.** Before the gap it located 55.91% of food discs within two pixels eight frames ahead. After 240,000 ticks on A alone it located 8.59%, below the 11.07% acquisition floor. Accuracy rebounded to 48.10% after just 2,000 more Discs ticks. By 6,000 it reached 49.32%, still 6.59 points below the reference.

[Compare forecasts](/home/user/data/research/visual-motor-agent/exp_00241/comparison.html) · [Watch the movie](/home/user/data/research/visual-motor-agent/exp_00241/videos/forecast.mp4) · [Full scores](/home/user/data/research/visual-motor-agent/exp_00241/summary.json) · [Matched outcomes](/home/user/data/research/visual-motor-agent/exp_00241/retention.json)

![Input, truth, reconstruction and predictions before the absence, at its end and after return](images/forecast.png)

## What one predictor saw

A displays all 16 letters from a through p in a 4 × 4 grid. Every seven ticks each letter moves one position to the right along a single ring in reading order. Here we paired A with the [moving Discs world](../00223-four/README.md). The model passively watches two solid food discs and two checkered poison discs moving amid smaller dots. We took the first 486,000 frames in order from the [vm-00196](../00196-returns/README.md) seed 1 recording. The first 480,000 appeared during alternation and the last 6,000 appeared after the gap. The original replay draws were omitted.

This follows [vm-00240](../00240-substitution/README.md). All A episodes use the same pixels and order as that study. Here a single frame already distinguishes Discs from A. This tests sharing a predictor across visually distinct worlds. The two runs use different GPUs and different evaluation tasks. A percentage correct on letters and a percentage of disc centers within two pixels have different meanings.

A fresh seed 1 Transformer with six layers, width 192 and four heads receives 24 grayscale frames of 64 × 64 pixels and forecasts the next eight jointly. We kept [the shared vision model](../00222-duration/README.md) frozen at its 80k checkpoint. Each update minimized latent plus pixel mean squared error on the newest complete window using AdamW at 0.00003 with zero weight decay. There was no replay, world label, supplied clock or expert selection. Each 500-tick episode started with an empty observation window. Letter pages started at age zero. We kept the predictor and optimizer across all switches.

We alternated A then Discs every 500 ticks for 960,000 ticks. At 959,500 the last episode was A. At 960,000 it was Discs. Over the next 240,000 ticks we trained only on A, then only on Discs for 6,000 ticks. This gives 2,412 episodes × 469 updates, or 1,131,228 updates. The 1,200,000-tick test is the last measurement of retention **before** any return training. The two later checks measure relearning. Every exam used frozen weights and open recordings 1001, 3001, 3002 and 3003. We left the final exam closed.

## Acquisition and retention

Letter accuracy counts exact matches at +7 over 128 unseen grids × seven display ages × 16 cells per grid. These are 896 pages per rule. The seven ages of each grid are correlated. A letter rule needs ten percentage points above the best of copying, initialization and 6.25% uniform chance, plus two points over initial clear hits. The exact floor is 16.25%. Clear hits require a correct glyph within 20% of ink-to-paper contrast in pixel RMSE. The [motion reader](../dev/cross_discs.py) measures how often it locates each target center within two pixels at +8. Four recordings contribute 256 origins each with two targets per kind for 2,048 food and 2,048 poison targets. The [reader](../dev/wm_measures.py) compares the forecast with the true disc template at offsets of up to eight pixels per axis from the true center. A nondetection means no positive match in this local search. It leaves open whether a disc appeared elsewhere in the frame. A detection more than two pixels away counts as a miss for accuracy but is excluded from nondetections. The acquisition floor for food is 11.07%, ten points above the better of initialization and copying. Both tasks must pass at both pre-gap checks. Poison is a secondary measure.

| Tick or interval | Last | A % | Food % | Food undetected % | Poison % | Poison undetected % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Start | — | 0.17 | 1.03 | 0.00 | 2.39 | 0.00 |
| 96,000 | Discs | 84.39 | 4.93 | 41.31 | 15.72 | 24.71 |
| 192,000 | Discs | 85.85 | 12.11 | 35.69 | 25.68 | 14.94 |
| 480,000 | Discs | 86.90 | 34.57 | 6.20 | 46.09 | 8.30 |
| 720,000 | Discs | 87.21 | 47.36 | 2.88 | 52.54 | 3.66 |
| 959,500 | A | 87.70 | 54.39 | 1.03 | 60.35 | 1.66 |
| 960,000 | Discs | 88.09 | 55.91 | 0.93 | 61.62 | 1.07 |
| 3k away | A | 87.21 | 56.84 | 0.78 | 62.94 | 1.17 |
| 12k away | A | 87.11 | 56.84 | 0.73 | 63.43 | 0.83 |
| 48k away | A | 87.41 | 53.125 | 0.93 | 60.30 | 0.78 |
| 96k away | A | 87.22 | 44.73 | 1.76 | 54.59 | 1.95 |
| 144k away | A | 88.46 | 33.64 | 3.96 | 46.19 | 3.56 |
| 192k away | A | 89.60 | 18.70 | 10.94 | 33.74 | 5.52 |
| 240k away | A | 89.49 | 8.59 | 24.41 | 21.97 | 10.99 |
| 2k back | Discs | 89.49 | 48.10 | 2.69 | 53.81 | 5.66 |
| 6k back | Discs | 89.31 | 49.32 | 1.22 | 56.49 | 2.93 |

After acquisition we count a fall of at least ten percentage points from tick 960,000 as substantial. A fall below the acquisition floor counts as loss of the skill. Recovery requires returning to within two points of the pre-gap score or higher. The reference is the checkpoint just after practicing Discs. Comparing against the adjacent A checkpoint helps show the effect of the last episode.

The model passed both acquisition checks. Food accuracy was 2.78 percentage points below the reference after 48k ticks of A. The first saved decline of at least ten points came at 96k. After 240k, food accuracy had fallen by 47.31 points. The decline ranged from 44.53 to 48.83 points across the four recordings. Poison accuracy also fell, from 61.62% to 21.97%. A stayed above 87% at every gap check.

**Relearning was fast and incomplete.** Food accuracy jumped by 39.50 points in the first 2k ticks back. Neither return checkpoint cleared the recovery threshold of 53.91%. The fresh control was only at 4.20% after 96k ticks. The quick rebound is consistent with retained useful information. The control saw a different segment of the recording and had no prior training, so this comparison cannot isolate what survived.

The substitution run retained its performance under the same schedule. We checked that the two initial predictor weight vectors matched and all 1,440 A episode hashes were identical. Sharing the vision system and seeing identical A data did not guarantee similar retention. Forgetting occurred even with vision frozen. We have no comparison here with live vision.

## Controls and timing

[A alone](../00226-shift/README.md) reached 80.93% at 48k. We trained a separate Discs control for 96,000 ticks (90,048 updates) from the same initialization. Its weights and optimizer state never entered the alternating run. The control covers early learning. It gives no estimate for Discs alone at 480k.

The +1 page stays unchanged in six of seven cases. Copying gets 85.71% at +1 and zero at +7. “First” is the first change at +7 minus the age, measured in ticks since the last page change. All other columns use +7. The reconstruction row gives vision the true eight future frames. The predictor can partly compensate for reconstruction errors, so this score is only a reference. “Pages” counts exact pages out of 896. “Copy” measures predictions equal to the last observed letter.

| Source | Rule | +1 % | First % | +7 % | Clear hits % | Pages | Copy % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial | A | 57.34 | 0.19 | 0.17 | 0.05 | 0 | 75.37 |
| Reconstruction | A | 73.17 | 63.63 | 89.57 | 87.00 | 749 | 4.35 |
| 959,500 | A | 79.99 | 63.30 | 87.70 | 86.29 | 763 | 7.92 |
| 960,000 | A | 79.69 | 63.69 | 88.09 | 86.10 | 761 | 7.78 |
| 48k away | A | 80.59 | 62.22 | 87.41 | 86.21 | 757 | 8.48 |
| 240k away | A | 80.97 | 64.38 | 89.49 | 87.05 | 765 | 6.56 |
| 2k back | A | 79.14 | 64.78 | 89.49 | 86.20 | 742 | 6.77 |
| 6k back | A | 74.00 | 65.25 | 89.31 | 84.65 | 704 | 6.77 |

Food and poison counts are out of 2,048 each at +8. Every target is visible in the ground truth.

| Source | Food hits | Food % | Undetected food | Poison hits | Poison % | Undetected poison |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial | 21 | 1.03 | 0 | 49 | 2.39 | 0 |
| Copy | 22 | 1.07 | 0 | 45 | 2.20 | 0 |
| Actual | 2048 | 100.00 | 0 | 2048 | 100.00 | 0 |
| Reconstruction | 2048 | 100.00 | 0 | 2048 | 100.00 | 0 |
| Solo 48k | 14 | 0.68 | 788 | 64 | 3.12 | 427 |
| Solo 96k | 86 | 4.20 | 1203 | 219 | 10.69 | 680 |
| 959,500 | 1114 | 54.39 | 21 | 1236 | 60.35 | 34 |
| 960,000 | 1145 | 55.91 | 19 | 1262 | 61.62 | 22 |
| 48k away | 1088 | 53.125 | 19 | 1235 | 60.30 | 16 |
| 240k away | 176 | 8.59 | 500 | 450 | 21.97 | 225 |
| 2k back | 985 | 48.10 | 55 | 1102 | 53.81 | 116 |
| 6k back | 1010 | 49.32 | 25 | 1157 | 56.49 | 60 |

At age zero the page has just changed and +7 coincides with the first new frame. Ages 1–6 put +7 later in the changed page. See the [full scores](/home/user/data/research/visual-motor-agent/exp_00241/summary.json) for every age and checkpoint.

| Check | Age | A % |
| --- | ---: | ---: |
| 960,000 | 0 | 16.94 |
| 960,000 | 1–6 | 99.94 |
| 240k away | 0 | 26.56 |
| 240k away | 1–6 | 99.98 |
| 6k back | 0 | 28.71 |
| 6k back | 1–6 | 99.41 |

## What changed on the same examples

This [extra breakdown](../dev/cross_retention.py) was added during training and leaves the planned decisions unchanged. We match each target to its outcome at tick 960,000. “Kept” counts hits both times, “Lost” counts hits only at the reference and “Gained” counts hits only at the later test. A hit means the same food disc at the same exam origin is within tolerance. “Now undetected” counts lost hits for which the detector now finds nothing. The last two columns measure current accuracy across all food targets with no recorded turn (1,194) or at least one turn (854) in the next eight ticks. Contacts can move a disc even without a recorded change of velocity.

| Check | Kept | Lost | Gained | Now undetected | No turn % | Turn % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 960,000 | 1145 | 0 | 0 | 0 | 72.53 | 32.67 |
| 48k away | 991 | 154 | 97 | 1 | 68.59 | 31.50 |
| 240k away | 131 | 1014 | 45 | 240 | 10.13 | 6.44 |
| 2k back | 821 | 324 | 164 | 4 | 64.91 | 24.59 |
| 6k back | 807 | 338 | 203 | 3 | 67.50 | 23.89 |

Only 131 of the original 1,145 food hits (11.44%) were also correct after the full gap. Among 1,014 lost hits, 774 had positive local matches more than two pixels from the target. The other 240 had no positive local match. At 6k back, the model hit 807 of the original targets and 203 others. Both motion groups declined during the gap. By 6k back, targets with a turn still trailed their reference by 8.78 points, compared with 5.03 points for those without a recorded turn.

The table below shows food hits out of 512 targets per recording at +8.

| Recording | Before gap | 240k away | 2k back | 6k back |
| --- | ---: | ---: | ---: | ---: |
| 1001 | 282 | 36 | 256 | 279 |
| 3001 | 270 | 42 | 238 | 239 |
| 3002 | 294 | 44 | 235 | 243 |
| 3003 | 299 | 54 | 256 | 249 |

## Reproduction

Run these commands from the experiment directory in a clean checkout with the project’s CPU and GPU Python environments. Use the original frozen [vm-00222 vision weights](../00222-duration/README.md) and the vm-00196 seed 1 Discs tape under the default data path in the Makefile. Set a new output directory to keep the original run intact.

```sh
export OUT="$(mktemp -d)"
export CARD=0
make test parity
make run score
make tables check media
make verify
../dev/venv/bin/python -B ../dev/cross_retention.py --out "$OUT" > "$OUT/retention.json"
```

The independent CPU audit rebuilds the training inputs, verifies episode hashes and optimizer clocks, samples predictions and recounts the scores from archived pixels. This is an exploratory result from a single seed.

A clean export of `exp/vm-00241` matched the recorded source and configuration hashes and passed all 84 tests. Repeating the 96k control reproduced every saved checkpoint and the full training trace byte for byte. For the long run we used the original mixed checkpoints and audited the input stream and training trace. Recomputing the forecasts for both runs reproduced every forecast, the summary, retention counts, figure, video and interactive comparison byte for byte.

## Next

Use this schedule to compare brief, spaced Discs reminders with the uninterrupted gap. Keep the total number of A and Discs updates fixed. Score just before each reminder to distinguish stable retention from repeated relearning.
