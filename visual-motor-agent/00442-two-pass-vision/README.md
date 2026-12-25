# vm-00442 · Can a second reconstruction loss stabilize the board?

**Complete · 2026-12-25.** Source `exp/vm-00442` · [Plan](../tasks/00457-two-pass-vision.md) · [Reproduce](Makefile)

**Training through two passes kept 756/792 clean boards and 753/792 noisy boards correct through 1,000 ordinary reconstructions.** With the game's speckled commands, training through one pass kept 459 and 413 correct throughout. The second loss improved retention substantially, but the model sometimes changed the command. Averaging each command square by hand between passes still led with 784/792 and no command failures.

[Compare frames](/home/user/data/research/visual-motor-agent/exp_00442/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00442/videos/forecast.mp4) · [Scores](/home/user/data/research/visual-motor-agent/exp_00442/summary.json) · [Every pass](/home/user/data/research/visual-motor-agent/exp_00442/retention.csv) · [Failures by layout](/home/user/data/research/visual-motor-agent/exp_00442/failures.json) · [40k weights](/home/user/data/research/visual-motor-agent/exp_00442/Twice/vision_40000.pt)

![Exact object placement at each reconstruction pass on the same clean and noisy boards](images/retention.png)

## Which boards and moves survived?

Each entry counts clips out of 792. Board columns show **correct at pass 1,000 / correct on every pass**. We read the command separately. The last column requires the intended square to stay brightest and above threshold on every pass, or all five squares to stay below threshold for Off.

| Command at input | Noise σ | Once | Once + averaging | Twice | Twice, command throughout |
|---|---:|---:|---:|---:|---:|
| Speckled | 0 | 469 / 459 | 784 / 784 | 756 / 756 | 786 |
| Speckled | 25 | 421 / 413 | 784 / 784 | 753 / 753 | 790 |
| Uniform | 0 | 462 / 460 | 784 / 784 | 785 / 785 | 791 |
| Uniform | 25 | 445 / 438 | 784 / 784 | 780 / 780 | 787 |
| Off | 0 | 792 / 792 | 792 / 792 | 792 / 792 | 792 |
| Off | 25 | 792 / 792 | 792 / 792 | 792 / 792 | 792 |

**Both lit conditions failed the planned test.** Both exceeded the required gain of 40 final boards at each noise level and improved the uninterrupted counts. Neither kept every command correct. Neither matched manual averaging at both noise levels. The separate 99% endpoint retention test passed for Off at both noise levels and for clean Uniform. It requires at least 785 of 792 boards.

With Speckled, Twice finished at **95.45% clean and 95.08% noisy**. Compared with Once, the clean result gained 288 boards and lost one, the noisy result gained 334 and lost two. Compared with manual averaging, Twice rescued all eight previously failed boards at each noise level but lost 36 others on clean starts and 39 on noisy starts.

All boards and commands passed the first reconstruction. Speckled edge error fell from 0.872 to 0.679 gray levels on clean clips and from 1.235 to 1.114 on noisy clips. Some errors increased. Mean absolute error on the noisy board area rose from 0.265 to 0.284. Lower edge error alone would give an incomplete picture.

## Where did it go wrong?

The first incorrect Speckled board appeared at pass 30 clean and 41 noisy. The first command error came later, at 67 and 186 respectively. All eight Speckled clips with a command error started with Left. One noisy clip recovered the correct command by pass 1,000. The winning square stayed bright throughout. At the last pass the cursor was wrong in 35 clips at each noise level. The target remained correct in every clip. These patterns come from inspecting the failures after scoring. The command is fixed per layout, so the test cannot tell whether Left itself is the problem.

![The two-pass model retains the cursor on layout 37 and the ring on layout 14. The center column shows the raw output before manual averaging.](images/accuracy.png)

The viewer shows two examples where the methods differ. At zero obstacles, clean Speckled layout 37 loses its cursor with Once. Clean Uniform layout 14 gains an extra cursor inside the ring with manual averaging. Twice keeps both examples intact. The table includes all failures.

## How the comparison works

[Once](../00439-many-obstacles/README.md) and [Twice](../dev/twopass.py) started from the same [shared vision](../00222-duration/README.md) weights. Each saw the same 1,920,000 training clips in 40,000 batches of 48. Half had a lit command. Obstacles ranged from zero to ten and the noise scale was uniform from 0 to 25. AdamW used a learning rate of 0.0003 for 24k updates and 0.0001 thereafter.

Twice reconstructs the noisy clip and feeds the four decoded frames through the same encoder and decoder again. Between passes it clamps and rounds to 8-bit levels. The backward computation treats rounding as the identity inside the range. Both losses use the same clean target, weighting bright pixel errors more heavily and penalizing errors in horizontal and vertical differences. We backpropagate their mean once. This adds computation while holding the optimizer steps and examples fixed.

We froze the model at 40k and used the [ordinary feedback test](../00440-command-texture/README.md) and the same inputs as [manual averaging](../00441-flat-feedback/README.md). For each of 60 held cursor–target pairs and 12 overlaps, we added obstacles one at a time from zero to ten. The resulting 792 clips per condition share base layouts. Only the initial clip receives noise. Speckled lights 48 of 64 pixels in one square per frame, Uniform fills it at level 181, and Off leaves the strip dark. Each next pass receives the previous four frames rounded to 8-bit pixels. Only the manual reference replaces each square with its own mean each frame.

We require all 36 cells to match the correct objects in all four frames using nearest sharp templates. Ties fail. We read commands from the five square means over all four frames. A tie is an error. A second square above threshold is allowed if the intended square still wins outright. This static, single-seed test has no Transformer or simulator moves. It measures drift in a reconstruction loop. It cannot establish the accuracy of predicted moves or imagined future boards. The closed exam stayed sealed.

## Reproduction and checks

With the archives for vm222, vm439, vm440 and vm441 available, run these commands here using a fresh output directory.

```sh
make test run OUT=/tmp/vm442-copy
../dev/venv/bin/python ../dev/twopass_curve.py --out /tmp/vm442-copy \
  --control ~/data/research/visual-motor-agent/exp_00440 \
  --filter ~/data/research/visual-motor-agent/exp_00441
```

[Verification](../dev/twopass_verify.py) rebuilt the training layouts, checked the matched schedule and sampled inputs, verified the checkpoints, scores and paired comparisons, and repeated 264 one-step reconstructions on CPU within one gray level. The browser and media checks compared displayed frames, command labels, counts, image crops and video panels with the saved outputs.

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00442/tag-verification.log) passed 137 tests, the visual audits and CPU checks. It regenerated the scores, pass-by-pass table, chart, still image, interactive viewer and video byte for byte. A separate clean replay of the same training and evaluation code reproduced the schedule, both losses for all 40,000 updates, all seven checkpoints, final optimizer, 4,752,000 pass records and all saved reconstructions byte for byte.

## Next

Use a matched cursor-only experiment to find out whether improved reconstruction buys better prediction. Start with fresh predictors, then score real play and imagined rollouts on the same checkpoints. The [cursor repeat plan](../notes/cursor-repeat-plan.md) lists the 20 relevant studies and which comparisons can share a run.
