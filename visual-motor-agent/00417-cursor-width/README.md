# vm-00417 · How small can a Transformer be and still play the cursor game?

**Complete · 2026-12-24.** Source `exp/vm-00417` · [Plan](../tasks/00432-cursor-width.md) · [Square game](../00411-cursor-squares/README.md) · [Makefile](Makefile)

**W96 was the smallest tested model with clear partial play.** It used 686,080 parameters and clicked 33/180 first targets. At the next smaller width, W48 with 177,184 parameters, the model never completed a held start at any of nine checks. W192 reached 138/180. Even this full-size model fell six starts short of the 80% target after training from scratch.

[Compare the six sizes](/home/user/data/research/visual-motor-agent/exp_00417/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00417/videos/forecast.mp4) · [All scores](/home/user/data/research/visual-motor-agent/exp_00417/summary.json)

## What changed?

We narrowed the hidden representation while keeping the original six Transformer blocks and four attention heads. W192 means width 192, or 48 values per head. W4 is the narrowest possible width for these four equal-sized heads. The feed-forward width stayed four times the hidden width. Parameter counts include the predictor's projections, position parameters and normalization. The same frozen encoder and decoder served every size and are excluded from the count.

All six predictors started from fresh weights, including W192. This gives every size the same experience. The old P1 starting weights only fit W192. The [earlier cursor checkpoint](../00411-cursor-squares/README.md) therefore provides context outside the matched comparison. Its full-size model entered cursor practice with previous world training and solved all 180 held starts after practice.

The board remained six by six in a 64 × 64 image. Five squares encode up, down, left, right and click. A teacher demonstration activates 48 pixels of one square per frame. Every model saw the exact same 100,000 demonstrations from vm-00411, in order. One Adam update at 0.00003 followed each demonstration. The model reads 24 frames and predicts eight. At test time the brightest command square averaged over the first four predicted frames determines the action. The simulator returns the result of that command. No learning occurs during gameplay tests.

## Which sizes could finish?

The main measure is clicking the first target in 12 actions on 180 held-out starts after 100k demonstrations. A second ring then appears with a fresh allowance of 12 actions. **Both** counts two successes on the same start. The size ratio divides W192's parameter count by the current model's. All first and both counts are out of 180.

| Width | Parameters | Size ratio | First | Success | Both | First ≥80% | Sustained | Below 10% late |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| W192 | 2,699,200 | 1.0× | 138 | 76.7% | 96 | Never | No | No |
| W96 | 686,080 | 3.9× | 33 | 18.3% | 8 | Never | No | No |
| W48 | 177,184 | 15.2× | 0 | 0.0% | 0 | Never | No | Yes |
| W24 | 47,152 | 57.2× | 0 | 0.0% | 0 | Never | No | Yes |
| W12 | 13,240 | 203.9× | 1 | 0.6% | 0 | Never | No | Yes |
| W4 | 2,152 | 1254.3× | 2 | 1.1% | 0 | Never | No | Yes |

We set the cutoffs before training. Strong play requires at least 144 first clicks at 100k. Sustained play requires that score at both 75k and 100k. The last column flags models with fewer than 18 first clicks at **each** of 50k, 75k and 100k. This is an operational definition of failure to learn useful complete play within the training budget.

Every width at or below 48 met the late failure criterion. The observed transition to partial success lies between W48 and W96 on this grid. None met the strong-play criterion. We therefore have neither a minimum reliable size nor evidence that any of these models is intrinsically untrainable.

![Cursor performance across six Transformer widths](images/accuracy.png)

## How fast did they learn?

Each cell gives **first / both** targets clicked out of 180. The rows are snapshots, so a change between rows may have happened at any point in the interval.

| Demonstrations | W192 | W96 | W48 | W24 | W12 | W4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 500 | 0 / 0 | 0 / 0 | 0 / 0 | 1 / 0 | 0 / 0 | 0 / 0 |
| 2k | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 6k | 0 / 0 | 8 / 0 | 0 / 0 | 0 / 0 | 2 / 0 | 0 / 0 |
| 12k | 0 / 0 | 0 / 0 | 0 / 0 | 1 / 0 | 1 / 0 | 0 / 0 |
| 25k | 0 / 0 | 0 / 0 | 0 / 0 | 2 / 0 | 8 / 0 | 0 / 0 |
| 50k | 36 / 9 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 75k | 84 / 44 | 5 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 100k | 138 / 96 | 33 / 8 | 0 / 0 | 0 / 0 | 1 / 0 | 2 / 0 |

W192 improved from 84 to 138 first targets in the last 25k demonstrations. W96 went from five to 33, including eight two-target completions at the end. The training budget ended during a period of improvement for both. Some early clicks disappeared later. For example, W12 clicked eight targets at 25k and only one at the end.

## Did they learn part of the game?

The first five measures use the 180 held-out starts. **Teacher** counts matching the teacher's first move, which gives horizontal movement priority. **Closer** counts first moves that reduce distance. **Reached** allows arriving without clicking. **Shortest** requires a click with no extra moves. Familiar boards are 180 starts allowed during teaching. The last column counts immediate clicks on 36 separate starts with the cursor already aligned. They have a static starting history, which differs from arriving at the ring during play.

| Width | Teacher | Closer | Reached | Clicked | Shortest | Familiar clicks | Aligned / 36 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| W192 | 163 | 170 | 138 | 138 | 132 | 153 | 13 |
| W96 | 102 | 102 | 33 | 33 | 31 | 49 | 35 |
| W48 | 78 | 78 | 22 | 0 | 0 | 2 | 0 |
| W24 | 75 | 75 | 15 | 0 | 0 | 0 | 0 |
| W12 | 75 | 75 | 16 | 1 | 0 | 4 | 0 |
| W4 | 13 | 19 | 2 | 2 | 1 | 5 | 33 |

### First action on each held board at 100k

The teacher starts left on 75 boards, right on 75, up on 15 and down on 15. A model always choosing left or always choosing right can match the teacher on 75 starts without using the board. Counts below use the first column of the saved actions on the first 180 starts. We independently reconstructed these commands from the predicted square pixels.

| Width | Up | Down | Left | Right | Click | Tie |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W192 | 17 | 12 | 72 | 79 | 0 | 0 |
| W96 | 0 | 0 | 150 | 30 | 0 | 0 |
| W48 | 0 | 0 | 134 | 46 | 0 | 0 |
| W24 | 0 | 0 | 180 | 0 | 0 | 0 |
| W12 | 0 | 0 | 0 | 180 | 0 | 0 |
| W4 | 0 | 7 | 13 | 2 | 158 | 0 |

W96 clicked immediately on 35/36 aligned starts and never opened with a click on the 180 unaligned held boards. It could distinguish those situations, but it opened exclusively left or right. W48 reached 22 held targets and clicked none. W24 and W12 always opened in a single direction, left and right respectively. Their 75 teacher matches are exactly what constant commands give here.

The smallest model illustrates why we need the whole game to measure skill. W4 clicked immediately on 33/36 aligned starts, but also opened with a click on 158/180 unaligned boards. It completed just two first targets and no second targets. Its high aligned score is consistent with a general tendency to click.

### Paired held starts at 100k

| Width | Only this model clicked | Only W192 clicked | Both clicked | Neither clicked |
| --- | ---: | ---: | ---: | ---: |
| W96 | 4 | 109 | 29 | 38 |
| W48 | 0 | 138 | 0 | 42 |
| W24 | 0 | 138 | 0 | 42 |
| W12 | 0 | 137 | 1 | 42 |
| W4 | 0 | 136 | 2 | 42 |

## Verification and limits

- [Training](../dev/cursorwidth_train.py) used seed 43201 for all fresh [predictors](../dev/latent_wm.py). W192, W48 and W12 trained on the RTX 4090. W96, W24 and W4 trained on the RTX 3090. All frozen assessments ran on the RTX 3090. Different training cards can change numerical trajectories.
- The [training audit](../dev/cursorwidth_verify.py) checked the demonstration schedule, initial weights, optimizer traces and saved checkpoints. It reconstructed the first and last optimizer updates per width. The trainer checked Adam clocks at each save. The independent checks inferred clocks from the dense update schedule.
- [Evaluation](../dev/cursorwidth_eval.py) checked that all six models started with identical gameplay forecasts. The output projection starts at zero. The [scorer](../dev/cursorwidth_scores.py) independently decoded the square pixels, reconstructed trajectories and checked 54 tests with 396 starts apiece. The [viewer and video](../dev/cursorwidth_media.py) use those trajectories. The closed exam remained sealed.
- One initialization per size, one fixed sequence and one learning rate. A model that has not learned by 100k could respond to more practice, different initial weights or a different learning rate. These results apply to this width sweep with a fixed six-layer predictor and frozen vision.

Use the project CPU and GPU environments and the vm-00222 and vm-00411 archives. Set DATA to their parent directory if needed. From this directory, with GPU indices in PCI bus order, run the following commands.

~~~bash
export OUT="$(mktemp -d)"
make test run CARD=1 EVAL_CARD=0
~~~

A clean export of `exp/vm-00417` matched the source manifest and passed 87 tests. We checked the reproduction commands. The export checked all six training traces and the first and last optimizer updates per size. From saved checkpoints it reproduced the new cursor forecasts, scores, chart, viewer and video byte for byte. It did not repeat full training.

## Next

Continue W48, W96 and W192 from the saved 100k weights and Adam moments on additional matched cursor demonstrations. Check whether W48 begins finishing the game and whether W96 and W192 cross 80%. This separates a slow start from a persistent limitation at the existing learning rate before trying intermediate widths.
