# vm-00408 · Does clearing the frame history protect cursor control?

**Complete · 2026-12-23.** Source `exp/vm-00408` · [Plan](../tasks/00423-cursor-switch.md) · [Trainer](../dev/command_train.py) · [Evaluation](../dev/command_eval.py) · [Controls](../dev/command_reference.py) · [Verification](../dev/command_verify.py) · [Media](../dev/command_media.py) · [Makefile](Makefile)

**No. Both histories fell below 80% at the eight-update check. After 16 updates neither could issue a first command on any of the 180 unseen starts.**

[Compare decisions from saved pixels](/home/user/data/research/visual-motor-agent/exp_00408/comparison.html) · [Video](/home/user/data/research/visual-motor-agent/exp_00408/videos/forecast.mp4) · [Scores](/home/user/data/research/visual-motor-agent/exp_00408/summary.json)

![First target, command quality and examples from the saved forecasts](images/accuracy.png)

## The first 500 updates

We resumed the same trained [vm-00407](../00407-cursor/README.md) weights and optimizer at 100,000 cursor decisions. Only the handling of frame history at the switch changed.

- **Mixed** carried the last 31 cursor frames into the first Discs update. Its first 31 windows spanned the switch.
- **Fresh** discarded the frames and waited for 32 Discs observations before updating. Every training example contained only Discs. Adam still retained the earlier moments.

The incoming stream was identical. After the first complete Discs window the two runs used the same sequence of pure windows. Fresh reached each positive update count 31 frames later. The table reports counts. The two first-click columns each have 180 starts, and Click ready uses 36.

| History | Updates | Discs frames | First | Both | Both optimal | Familiar first | Click ready |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed | 0 | 0 | 180 | 180 | 180 | 180 | 36 |
| Fresh | 0 | 0 | 180 | 180 | 180 | 180 | 36 |
| Mixed | 1 | 1 | 180 | 180 | 180 | 180 | 36 |
| Fresh | 1 | 32 | 180 | 180 | 180 | 180 | 36 |
| Mixed | 2 | 2 | 180 | 180 | 180 | 180 | 36 |
| Fresh | 2 | 33 | 180 | 180 | 180 | 180 | 36 |
| Mixed | 4 | 4 | 176 | 173 | 173 | 179 | 36 |
| Fresh | 4 | 35 | 180 | 180 | 180 | 180 | 36 |
| Mixed | 8 | 8 | 65 | 18 | 18 | 81 | 36 |
| Fresh | 8 | 39 | 5 | 0 | 0 | 5 | 9 |
| Mixed | 16 | 16 | 0 | 0 | 0 | 0 | 0 |
| Fresh | 16 | 47 | 0 | 0 | 0 | 0 | 0 |
| Mixed | 32 | 32 | 0 | 0 | 0 | 0 | 0 |
| Fresh | 32 | 63 | 0 | 0 | 0 | 0 | 0 |
| Mixed | 500 | 500 | 0 | 0 | 0 | 0 | 0 |
| Fresh | 500 | 531 | 0 | 0 | 0 | 0 | 0 |

The planned cutoff was 144 first clicks. At four updates the counts were 176 and 180. At eight, Mixed reached 65/180 (36.11%) and Fresh 5/180 (2.78%). The first sampled drop below threshold was at eight updates for both. The exact crossing could have occurred between checks.

**Elapsed frames change the comparison.** At Discs frame 32, Fresh had taken one step and still clicked all 180 first targets. Mixed had taken 32 steps and clicked none. By Discs frame 47, Fresh had taken 16 steps and it too clicked none. Waiting to train delayed the failure in frames. It did not preserve the behavior at matched update counts.

## What the Transformer drew

| History | Updates | Clear | Blank | Readable | Closer | Reached | Weight change, % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed | 0 | 720 | 0 | 180 | 180 | 180 | 0.000 |
| Mixed | 1 | 720 | 0 | 180 | 180 | 180 | 0.092 |
| Mixed | 2 | 720 | 0 | 180 | 180 | 180 | 0.210 |
| Mixed | 4 | 720 | 0 | 180 | 179 | 176 | 0.458 |
| Mixed | 8 | 419 | 16 | 97 | 97 | 65 | 0.899 |
| Mixed | 16 | 0 | 720 | 0 | 0 | 0 | 1.535 |
| Mixed | 32 | 0 | 720 | 0 | 0 | 0 | 2.286 |
| Mixed | 500 | 0 | 720 | 0 | 0 | 0 | 4.263 |
| Fresh | 0 | 720 | 0 | 180 | 180 | 180 | 0.000 |
| Fresh | 1 | 720 | 0 | 180 | 180 | 180 | 0.097 |
| Fresh | 2 | 720 | 0 | 180 | 180 | 180 | 0.224 |
| Fresh | 4 | 720 | 0 | 180 | 180 | 180 | 0.484 |
| Fresh | 8 | 56 | 334 | 11 | 11 | 11 | 0.971 |
| Fresh | 16 | 0 | 720 | 0 | 0 | 0 | 1.758 |
| Fresh | 32 | 0 | 720 | 0 | 0 | 0 | 2.557 |
| Fresh | 500 | 0 | 720 | 0 | 0 | 0 | 4.531 |

At eight updates every readable first move in both runs reduced the distance to the ring. The number of boards on which the model could give such a command differed sharply, 97 for Mixed and 11 for Fresh. By 16, all 720 first-decision tiles in each run were closest to blank. The model then received the same input again after each rejected action. These results establish a loss of usable control. They cannot distinguish a suppressed command output from loss of the navigation rule.

Weight change is the Euclidean distance from the pre-switch weights as a percentage of their norm. At eight updates it was under 1% in both runs. Its magnitude does not identify which changes affected behavior.

## What counts as success?

We reused the [cursor puzzle](../00407-cursor/README.md), its exact reader and fixed open tests. A frozen Transformer sees 24 grayscale frames and forecasts eight. It can move one cell or click only by drawing U, D, L, R or C in the top-left tile. Three of the first four predicted tiles must agree. We read the full alphabet plus blank, reject ties and require an RMS error at most 20% of the ink contrast. An invalid command spends a decision. The simulator returns the actual outcome, including the new target after a hit. The model receives no coordinates or teacher corrections.

Each trial starts with 24 copies of the board with no command. The main score counts first targets clicked within 12 decisions on 180 withheld ordered pairs. The next target grants 12 more decisions with history preserved. Both optimal means finishing both legs without any extra moves. A shortest path in either order counts. The second legs reuse 104 distinct reserved pairs. Some intermediate positions can be familiar. Separate checks use 180 matched training pairs and 36 boards already aligned for a click. No held-out pair appeared in demonstrations, even as an intermediate state or a spawn. We used no training replay, no world labels and no closed exam.

For the first decision, Clear counts the individual readable command tiles and Blank counts unique nearest matches to blank, each out of 720. The remaining tiles include unclear marks and other letters. Readable counts valid first actions out of 180 after voting. All checks are separate frozen rollouts. The viewer shows a fixed subset of trials with scores computed on the full test.

## Controls and limits

Both continuations used ordinary updates to all 2,699,200 parameters on the 4090 at 0.00003, with the original Adam moments, step counts and last selection. The loss was latent plus pixel mean squared error. This is one switch from one learned model. Clearing frames does not clear Adam's memory, change the new world or reduce the number of updates being compared. Mixed windows were unnecessary for failure here. The test does not rule out their influence on severity.

The Mixed training trace matched the original for all 500 updates, as did the first updated optimizer state, and the weights and trajectories at 0, 32 and 500. We checked all 16 predictor snapshots, both input sequences and four Adam updates per run against independently reconstructed inputs and gradients.

## Reproduction

Use the project CPU and GPU environments with archives for vm-00222, vm-00241, vm-00402 and vm-00407. The training code uses the [same Transformer](../dev/latent_wm.py), [frozen vision](../dev/shared_vision.py) and [Adam implementation](../dev/salience.py) as the previous study. The Makefile runs the checks after training. In production the two cards could evaluate completed snapshots and train other runs concurrently. No training process saw a test result.

```sh
export OUT="$(mktemp -d)"
make test run CARD=1 EVAL_CARD=0
```

Card 1 is the 4090. Card 0 is the 3090. We saved the four command tiles for every decision plus all eight forecast frames for four fixed starts per checkpoint. We independently reconstructed all 6,336 test trajectories from the command tiles, checked their input histories and recounted the scores.

A clean export of `exp/vm-00408` matched the source manifest and passed 112 tests. We checked the reproduction commands. From saved weights, the export reproduced the rollout archives, scores, chart, viewer and video byte for byte. This check did not repeat training.

## Next

The return study measures recovery after a longer absence. The learning-rate and random-update study asks whether limiting the changes per step can preserve control while learning to predict motion.
