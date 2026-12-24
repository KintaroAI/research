# vm-00409 · How quickly does cursor control come back?

**Complete · 2026-12-23.** Source `exp/vm-00409` · [Plan](../tasks/00424-cursor-return.md) · [Trainer](../dev/command_train.py) · [Evaluation](../dev/command_eval.py) · [Controls](../dev/command_reference.py) · [Verification](../dev/command_verify.py) · [Media](../dev/command_media.py) · [Makefile](Makefile)

**At 6,000 demonstrations the returning Transformer clicked 175 of 180 first targets. At the same point in its initial practice it had clicked 17. By 12,000 return demonstrations it completed both clicks optimally on all 180 unseen starts.**

[Compare decisions from saved pixels](/home/user/data/research/visual-motor-agent/exp_00409/comparison.html) · [Video](/home/user/data/research/visual-motor-agent/exp_00409/videos/forecast.mp4) · [Scores](/home/user/data/research/visual-motor-agent/exp_00409/summary.json)

![First target, command quality and examples from the saved forecasts](images/accuracy.png)

## Learning and relearning

The [original 500-decision test](../00407-cursor/README.md) had ended with zero successful clicks. We extended that exact practice sequence to 12,000. The first comparison uses P1 learning the task for the first time. The second follows 100,000 cursor demonstrations and 200,000 updates on other worlds.

The first-click columns count trials out of 180. Both and Both optimal refer to the held-out starts. Click ready is a separate test on 36 aligned boards. The numbers of decisions below are training updates within each practice period.

| Practice | Decisions | First | Both | Both optimal | Familiar first | Click ready |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial | 0 | 0 | 0 | 0 | 0 | 0 |
| Return | 0 | 0 | 0 | 0 | 0 | 0 |
| Initial | 32 | 0 | 0 | 0 | 0 | 0 |
| Return | 32 | 0 | 0 | 0 | 0 | 0 |
| Initial | 100 | 0 | 0 | 0 | 0 | 0 |
| Return | 100 | 0 | 0 | 0 | 0 | 0 |
| Initial | 500 | 0 | 0 | 0 | 0 | 0 |
| Return | 500 | 0 | 0 | 0 | 0 | 0 |
| Initial | 2,000 | 0 | 0 | 0 | 0 | 31 |
| Return | 2,000 | 0 | 0 | 0 | 0 | 0 |
| Initial | 6,000 | 17 | 0 | 0 | 27 | 36 |
| Return | 6,000 | 175 | 171 | 164 | 177 | 36 |
| Initial | 12,000 | 171 | 165 | 163 | 180 | 36 |
| Return | 12,000 | 180 | 180 | 180 | 180 | 36 |

At 6,000 decisions the returning model achieved **97.22%** first-click success versus **9.44%** initially. It finished both targets on 171 starts versus none. The 80% criterion required 144 first clicks and the recovery criterion required 171, within five points of the perfect pre-absence score. Both thresholds were first observed at 6,000 on return and 12,000 initially. With no samples between 2,000 and 6,000 or between 6,000 and 12,000, we cannot infer an exact speed ratio. The initial run eventually became perfect at 24,000.

## The command channel

| Practice | Decisions | Clear | Blank | Readable | Closer | Reached |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial | 0 | 0 | 720 | 0 | 0 | 0 |
| Return | 0 | 0 | 720 | 0 | 0 | 0 |
| Initial | 32 | 0 | 720 | 0 | 0 | 0 |
| Return | 32 | 0 | 720 | 0 | 0 | 0 |
| Initial | 100 | 0 | 360 | 0 | 0 | 0 |
| Return | 100 | 0 | 364 | 0 | 0 | 0 |
| Initial | 500 | 169 | 0 | 0 | 0 | 0 |
| Return | 500 | 0 | 0 | 0 | 0 | 0 |
| Initial | 2,000 | 1 | 0 | 0 | 0 | 0 |
| Return | 2,000 | 18 | 0 | 0 | 0 | 0 |
| Initial | 6,000 | 588 | 0 | 145 | 91 | 17 |
| Return | 6,000 | 708 | 0 | 179 | 179 | 175 |
| Initial | 12,000 | 713 | 0 | 178 | 177 | 171 |
| Return | 12,000 | 720 | 0 | 180 | 180 | 180 |

Being able to click immediately did not predict navigation early in training. At 2,000 demonstrations the initial model clicked 31 of 36 already aligned boards and still completed zero held-out first clicks. The returning model clicked zero aligned boards at that same check. By 6,000, both passed all 36 immediate clicks, yet the returning model issued a first move toward the goal on 179 unseen starts versus 91 initially. Reporting the commands alone would miss the difference between an isolated action and a completed sequence.

## What counts as success?

We reused the [cursor puzzle](../00407-cursor/README.md), its exact reader and fixed open tests. A frozen Transformer sees 24 grayscale frames and forecasts eight. It can move one cell or click only by drawing U, D, L, R or C in the top-left tile. Three of the first four predicted tiles must agree. We read the full alphabet plus blank, reject ties and require an RMS error at most 20% of the ink contrast. An invalid command spends a decision. The simulator returns the actual outcome, including the new target after a hit. The model receives no coordinates or teacher corrections.

Each trial starts with 24 copies of the board with no command. The main score counts first targets clicked within 12 decisions on 180 withheld ordered pairs. The next target grants 12 more decisions with history preserved. Both optimal means finishing both legs without any extra moves. A shortest path in either order counts. The second legs reuse 104 distinct reserved pairs. Some intermediate positions can be familiar. Separate checks use 180 matched training pairs and 36 boards already aligned for a click. No held-out pair appeared in demonstrations, even as an intermediate state or a spawn. We used no training replay, no world labels and no closed exam.

For the first decision, Clear counts the individual readable command tiles and Blank counts unique nearest matches to blank, each out of 720. The remaining tiles include unclear marks and other letters. Readable counts valid first actions out of 180 after voting. All checks are separate frozen rollouts. The viewer shows a fixed subset of trials with scores computed on the full test.

## Continuity and interpretation

We restored the ordinary predictor, first and second Adam moments, clocks and previous selection at update 300,500. The 500th return demonstration had clicked the first target. We regenerated the sequence with seed 42203 and rebuilt the 24-frame history for the next decision, including that click and the second target. Only the remaining 11,500 demonstrations produced new gradient updates. Adam used 0.00003 on all weights with the same latent plus pixel loss. All 12,000 return decisions used 1,368 fresh starts and included 2,734 teacher clicks.

The initial demonstrations used seed 42202. The two practice periods also differed in optimizer state and prior experience. Faster observed recovery is consistent with retained information, including a possible benefit from the intervening worlds. The test cannot isolate which knowledge survived or prove a particular memory mechanism. It covers one life on the same board geometry.

We matched all seven initial snapshots and the four shared return snapshots to the original weights, predicted command pixels, trajectories and scores. We checked the continuation history, optimizer state, all 11,500 new trace rows and independently recomputed the first, sixth and last continuation updates.

## Reproduction

Use the project CPU and GPU environments with archives for vm-00222, vm-00241, vm-00402 and vm-00407. The training code uses the [same Transformer](../dev/latent_wm.py), [frozen vision](../dev/shared_vision.py) and [Adam implementation](../dev/salience.py) as the previous study. The Makefile runs the checks after training. In production the two cards could evaluate completed snapshots and train other runs concurrently. No training process saw a test result.

```sh
export OUT="$(mktemp -d)"
make test run CARD=1 EVAL_CARD=0
```

Card 1 is the 4090. Card 0 is the 3090. We saved the four command tiles for every decision plus all eight forecast frames for four fixed starts per checkpoint. We independently reconstructed all 5,544 test trajectories from the command tiles, checked their input histories and recounted the scores.

A clean export of `exp/vm-00409` matched the source manifest and passed 112 tests. We checked the reproduction commands. From saved weights, the export reproduced the rollout archives, scores, chart, viewer and video byte for byte. This check did not repeat training.

## Next

Compare the full acquisition, loss and return curves for lower-rate and randomly selected updates. A separate matched-history control would help determine how much of the faster recovery is specific to prior cursor training.
