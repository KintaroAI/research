# vm-00240 · Can one Transformer retain both movement and substitution?

**Complete · 2026-12-21.** Source `exp/vm-00240` · [Plan](../tasks/00255-substitution.md) · [Inputs](../dev/cross_data.py) · [Training](../dev/cross_train.py) · [Forecasts](../dev/cross_eval.py) · [Scoring](../dev/cross_scores.py) · [Audit](../dev/cross_check.py) · [Makefile](Makefile)

**The Transformer kept the substitution skill through 240,000 ticks of shifts alone.** At +7, substitution accuracy went from 88.25% before the gap to 89.14% at its end. On cells where the two rules demanded different answers, the predictor solved both histories 86.91% of the time before the gap and 86.80% after it. The two rules still admit a common solution.

[Compare forecasts](/home/user/data/research/visual-motor-agent/exp_00240/comparison.html) · [Watch the movie](/home/user/data/research/visual-motor-agent/exp_00240/videos/forecast.mp4) · [Full scores](/home/user/data/research/visual-motor-agent/exp_00240/summary.json) · [Matched outcomes](/home/user/data/research/visual-motor-agent/exp_00240/retention.json)

![Input, truth, reconstruction and predictions before the absence, at its end and after return](images/forecast.png)

## What one predictor saw

A displays all 16 letters from a through p in a 4 × 4 grid. Every seven ticks each letter moves one position to the right along a single ring in reading order. In [vm-00230](../00230-long-alternation/README.md) we paired this shift with its reverse. Could the predictor do more than switch directions? Here D keeps every position fixed and replaces the letter at that position every seven ticks. The next letter follows a fixed cycle, c → h → k → d → n → i → e → a → p → g → l → b → o → f → j → m → c.

For each held-out grid and age, the A and D histories end with identical pixels. The correct +7 answers differ for 13,349 of 14,336 cells. We require a correct answer for **both histories at the same cell** and evaluate the 13,349 disagreements separately. Always choosing the same answer on the same final image gets zero such pairs. The other 987 cells could be right by coincidence.

A fresh seed 1 Transformer with six layers, width 192 and four heads receives 24 grayscale frames of 64 × 64 pixels and forecasts the next eight jointly. We kept [the shared vision model](../00222-duration/README.md) frozen at its 80k checkpoint. Each update minimized latent plus pixel mean squared error on the newest complete window using AdamW at 0.00003 with zero weight decay. There was no replay, world label, supplied clock or expert selection. Each 500-tick episode started with an empty observation window. Letter pages started at age zero. We kept the predictor and optimizer across all switches.

We alternated A then D every 500 ticks for 960,000 ticks. At 959,500 the last episode was A. At 960,000 it was D. Over the next 240,000 ticks we trained only on A, then only on D for 6,000 ticks. This gives 2,412 episodes × 469 updates, or 1,131,228 updates. The 1,200,000-tick test is the last measurement of retention **before** any return training. The two later checks measure relearning. Every exam used frozen weights and open recordings 1001, 3001, 3002 and 3003. We left the final exam closed.

## Acquisition and retention

Letter accuracy counts exact matches at +7 over 128 unseen grids × seven display ages × 16 cells per grid. These are 896 pages per rule. The seven ages of each grid are correlated. A letter rule needs ten percentage points above the best of copying, initialization and 6.25% uniform chance, plus two points over initial clear hits. The exact floor is 16.25%. Clear hits require a correct glyph within 20% of ink-to-paper contrast in pixel RMSE. Reliable joint use requires both acquisitions and 25% joint accuracy on disagreements at **each** pre-gap check. Strong use requires 70% on each rule and 60% joint on disagreements at each check. A paired page has all 16 letters correct under both histories. “Both clear” uses the disagreement set and requires clear hits for both histories.

| Tick or interval | Last | A % | D % | Both on disagreements % | Both clear % | Both on all % | Paired pages |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Start | — | 0.17 | 0.00 | 0.00 | 0.00 | 0.00 | 0 |
| 96,000 | D | 9.03 | 89.07 | 6.68 | 4.39 | 8.56 | 0 |
| 192,000 | D | 87.86 | 88.50 | 85.54 | 83.89 | 85.64 | 672 |
| 480,000 | D | 89.20 | 88.20 | 86.67 | 85.66 | 86.72 | 763 |
| 720,000 | D | 88.96 | 88.77 | 86.80 | 85.69 | 86.89 | 763 |
| 959,500 | A | 89.81 | 88.34 | 86.91 | 85.80 | 86.95 | 764 |
| 960,000 | D | 89.61 | 88.25 | 86.91 | 85.69 | 86.94 | 765 |
| 3k away | A | 89.01 | 88.16 | 86.61 | 85.77 | 86.70 | 766 |
| 12k away | A | 88.88 | 88.08 | 86.73 | 85.59 | 86.77 | 764 |
| 48k away | A | 89.02 | 88.62 | 86.73 | 85.72 | 86.80 | 761 |
| 96k away | A | 88.43 | 89.15 | 86.88 | 85.70 | 86.96 | 768 |
| 144k away | A | 89.03 | 88.64 | 86.76 | 85.71 | 86.83 | 768 |
| 192k away | A | 89.18 | 88.92 | 86.97 | 85.71 | 87.05 | 768 |
| 240k away | A | 88.57 | 89.14 | 86.80 | 85.74 | 86.87 | 768 |
| 2k back | D | 88.92 | 88.56 | 86.88 | 85.77 | 86.93 | 768 |
| 6k back | D | 89.06 | 88.66 | 86.88 | 85.75 | 86.91 | 767 |

After acquisition we count a fall of at least ten percentage points from tick 960,000 as substantial. A fall below the acquisition floor counts as loss of the skill. Recovery requires returning to within two points of the pre-gap score or higher. The reference is the checkpoint just after practicing D. Comparing against the adjacent A checkpoint helps show the effect of the last episode.

At 96k the model did well on D and poorly on A after a D episode. By 192k it answered both histories correctly on 85.54% of disagreements. Both adjacent pre-gap checks passed the strong criterion. D gained 0.37 percentage points at 48k away and 0.89 points at 240k away. It stayed within a point of its pre-gap accuracy at every saved check during the gap. A stayed above 88% throughout that interval. D already cleared the recovery threshold before its return, and both later scores also cleared it. This run shows durable behavior under this schedule. A small rise of 0.89 points on one seed is weak evidence for any benefit from the gap.

## Controls and timing

[A alone](../00226-shift/README.md) reached 80.93% at 48k. We trained a separate D control for 96,000 ticks (90,048 updates) from the same initialization. Its weights and optimizer state never entered the alternating run. The control covers early learning. It gives no estimate for D alone at 480k.

The +1 page stays unchanged in six of seven cases. Copying gets 85.71% at +1 and zero at +7. “First” is the first change at +7 minus the age, measured in ticks since the last page change. All other columns use +7. The reconstruction row gives vision the true eight future frames. The predictor can partly compensate for reconstruction errors, so this score is only a reference. “Pages” counts exact pages out of 896. “Copy” measures predictions equal to the last observed letter.

| Source | Rule | +1 % | First % | +7 % | Clear hits % | Pages | Copy % | Other rule % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial | A | 57.34 | 0.19 | 0.17 | 0.05 | 0 | 75.36 | 1.45 |
| Reconstruction | A | 73.16 | 63.63 | 89.57 | 87.00 | 749 | 4.35 | 6.45 |
| Initial | D | 56.00 | 0.00 | 0.00 | 0.00 | 0 | 74.99 | 1.30 |
| Reconstruction | D | 73.79 | 62.34 | 88.93 | 86.34 | 745 | 4.42 | 6.28 |
| Solo 48k | D | 80.25 | 63.73 | 89.75 | 87.06 | 768 | 6.07 | 6.30 |
| Solo 96k | D | 80.43 | 63.83 | 89.26 | 86.77 | 768 | 6.57 | 6.19 |
| 959,500 | A | 80.20 | 65.33 | 89.81 | 87.07 | 764 | 6.19 | 6.53 |
| 959,500 | D | 80.70 | 63.02 | 88.34 | 86.89 | 768 | 7.33 | 6.18 |
| 960,000 | A | 80.55 | 65.03 | 89.61 | 86.92 | 765 | 6.44 | 6.47 |
| 960,000 | D | 80.90 | 62.86 | 88.25 | 86.50 | 768 | 7.67 | 6.10 |
| 48k away | A | 81.13 | 63.78 | 89.02 | 86.91 | 765 | 6.82 | 6.45 |
| 48k away | D | 80.94 | 63.11 | 88.62 | 86.49 | 764 | 7.06 | 6.17 |
| 240k away | A | 81.21 | 63.40 | 88.57 | 86.52 | 768 | 7.34 | 6.40 |
| 240k away | D | 80.59 | 63.33 | 89.14 | 86.81 | 768 | 6.65 | 6.23 |
| 2k back | A | 80.93 | 63.24 | 88.92 | 86.72 | 768 | 6.60 | 6.35 |
| 2k back | D | 80.94 | 62.95 | 88.56 | 86.54 | 768 | 7.11 | 6.17 |
| 6k back | A | 80.47 | 63.49 | 89.06 | 86.83 | 767 | 6.24 | 6.43 |
| 6k back | D | 80.72 | 63.04 | 88.66 | 86.52 | 768 | 6.78 | 6.19 |

“Other rule” includes the 987 targets where both answers agree.

At age zero the page has just changed and +7 coincides with the first new frame. Ages 1–6 put +7 later in the changed page. See the [full scores](/home/user/data/research/visual-motor-agent/exp_00240/summary.json) for every age and checkpoint.

| Check | Age | A % | D % | Both on disagreements % |
| --- | ---: | ---: | ---: | ---: |
| 960,000 | 0 | 27.39 | 17.77 | 8.55 |
| 960,000 | 1–6 | 99.98 | 100.00 | 99.97 |
| 240k away | 0 | 19.97 | 23.97 | 7.60 |
| 240k away | 1–6 | 100.00 | 100.00 | 100.00 |
| 6k back | 0 | 23.44 | 20.65 | 8.23 |
| 6k back | 1–6 | 99.99 | 100.00 | 99.99 |

## What changed on the same examples

This [extra breakdown](../dev/cross_retention.py) was added during training and leaves the planned decisions unchanged. We match each target to its outcome at tick 960,000. “Kept” counts hits both times, “Lost” counts hits only at the reference and “Gained” counts hits only at the later test. A hit requires both answers correct on a disagreement. The final four columns classify a subset of lost pairs where A still works but D now gives the A answer, repeats the last glyph, is blank or gives another glyph.

| Check | Kept | Lost | Gained | Shift | Copy | Blank | Other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 960,000 | 11602 | 0 | 0 | 0 | 0 | 0 | 0 |
| 48k away | 11530 | 72 | 48 | 1 | 9 | 1 | 16 |
| 240k away | 11537 | 65 | 50 | 1 | 1 | 1 | 19 |
| 2k back | 11547 | 55 | 51 | 1 | 3 | 2 | 9 |
| 6k back | 11550 | 52 | 48 | 0 | 0 | 1 | 7 |

Of the 11,602 disagreements solved under both histories before the gap, 11,537 (99.44%) were also solved at the end. Of those, 11,483 were correct at all eight saved checks from 960k through 1,200k. The remaining 54 were missed at least once and regained. All 65 losses were at age zero. In 22 of them A stayed correct. Only one of those 22 switched to the practiced shift when shown D. At ages 1–6, the model solved all 11,442 disagreements after the gap. The main remaining difficulty is predicting the first frame of a new page.

**One operation can still solve both letter tasks.** Take the current letter at any cell. Find where it appeared seven ticks ago. Read the letter now occupying that old location. That gives the next letter, whether the page shifted or changed by substitution. The lookup works on all 14,336 targets for each rule because every page contains all 16 letters exactly once. This proves that a common solution exists. The forecasts cannot tell us whether the Transformer used it or stored the substitution separately.

## Reproduction

Run these commands from the experiment directory in a clean checkout with the project’s CPU and GPU Python environments. Use the original frozen [vm-00222 vision weights](../00222-duration/README.md) under the default data path in the Makefile. Set a new output directory to keep the original run intact.

```sh
export OUT="$(mktemp -d)"
export CARD=1
make test parity
make run score
make tables check media
make verify
../dev/venv/bin/python -B ../dev/cross_retention.py --out "$OUT" > "$OUT/retention.json"
```

The independent CPU audit rebuilds the training inputs, verifies episode hashes and optimizer clocks, samples predictions and recounts the scores from archived pixels. This is an exploratory result from a single seed.

A clean export of `exp/vm-00240` matched the recorded source and configuration hashes and passed all 84 tests. Repeating the 96k control reproduced every saved checkpoint and the full training trace byte for byte. For the long run we used the original mixed checkpoints and audited the input stream and training trace. Recomputing the forecasts for both runs reproduced every forecast, the summary, retention counts, figure, video and interactive comparison byte for byte.

## Next

Repeat the comparison with repeated letters and missing letters on each grid. Score D separately on cells whose current letter was absent from every earlier distinct page in the observation window. No earlier transition in that history would show how to replace it.
