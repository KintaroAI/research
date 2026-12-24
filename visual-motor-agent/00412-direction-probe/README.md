# vm-00412 · Can we still read the next direction when the cursor loses its way?

**Complete · 2026-12-24.** Source `exp/vm-00412` · [Plan](../tasks/00427-direction-probe.md) · [Parent experiment](../00411-cursor-squares/README.md) · [Reproduce](Makefile)

**For a while, yes.** After Ordinary trained on Discs for 10,000 updates it clicked just 2 of 180 targets. The classifier fitted to its last block at the end of cursor training now always predicted Right. A new linear classifier reading the same frozen Transformer got the first move right on 147 boards, or 85% after weighting the four directions equally. After 200,000 updates away, that score fell to 43%. A classifier reading the frozen vision model alone already got 42%.

[Open the interactive comparison](/home/user/data/research/visual-motor-agent/exp_00412/comparison.html) · [Watch the 99-second video](/home/user/data/research/visual-motor-agent/exp_00412/videos/forecast.mp4) · [All scores and confusion matrices](/home/user/data/research/visual-motor-agent/exp_00412/summary.json)

Try start 2 at 200k away, around 0:57 in the video. The target requires **Left**. All four models issue Click immediately. All four original classifiers point the wrong way. All four newly fitted classifiers say Left. This example shows what the three readings mean. The tables cover every held-out start.

## What failed first?

We tested whether the direction was still readable inside a model that had lost cursor control. We took 61 saved checkpoints from the five-square experiment. No weights in the Transformer, encoder or decoder changed during these tests. Each checkpoint saw the same 180 unseen starts, each shown for 24 frames without any command lit.

- **Native** is the brightest of the five predicted squares, averaged over the first four forecast frames. This is the only rule that controlled the cursor. A Click or a tie is a wrong first move on every test board.
- **Fixed L6** is a linear classifier trained once after 100k cursor demonstrations. We kept its weights and intercept unchanged, even when applying it to the starting model. L6 is the output of the sixth and final Transformer block before normalization.
- **Refit L6** uses new classifier weights and an intercept fitted at each checkpoint on the same 228 labeled boards. This asks what a new reader could learn from the current representation. Neither classifier can click or play the game.

The teacher moves horizontally first. We average the percentage correct for Up, Down, Left and Right so that each direction has equal weight. There are 15 Up, 15 Down, 75 Left and 75 Right starts. Always choosing Right gets 75 of 180 correct and 25% balanced accuracy. A different move can still bring the cursor closer. **Clicks** count first targets reached and clicked within 12 actions in vm-00411. All other scores below concern a single move.

![Balanced first-move accuracy over time and the signals available after 200k updates away](images/accuracy.png)

### After 10k updates on Discs

| Update method | Clicks /180 | Native | Fixed L6 | Refit L6 | Refit correct /180 | Refit closer /180 | Refit on five brightnesses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 2 | 29.3% | 25.0% | 85.0% | 147 | 169 | 59.7% |
| Lower LR | 37 | 67.0% | 31.7% | 92.0% | 168 | 174 | 73.3% |
| Random 10% | 40 | 46.0% | 25.0% | 80.0% | 148 | 168 | 57.7% |
| Random 30% | 4 | 39.3% | 25.0% | 85.3% | 156 | 169 | 54.3% |

Ordinary chose Down on 166 starts. The new L6 reader correctly classified 14/15 Up, 13/15 Down, 59/75 Left and 61/75 Right. Its advantage over using just the five brightnesses was 25.3 points. Even the five brightnesses still contained information the brightest-square rule missed.

The largest change across layers was between blocks four and five. At this check the refitted classifiers scored 42.7–48.3% on block four and 84.3–95.3% on block five. We only sampled tokens over the command strip. The result cannot tell us where the rest of the network stores information.

### After 100k Discs and 100k Breakout updates

This was the primary test, at 300k total updates. The initial P1 Transformer scored **38%** with a newly fitted L6 reader and the unchanged vision code scored **42%**. The last column is the highest L6 score among 32 shuffled training-label controls at this check.

| Update method | Clicks /180 | Native | Fixed L6 | Refit L6 | Refit correct /180 | Refit closer /180 | Best shuffle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 0 | 4.3% | 25.0% | 43.0% | 81 | 133 | 36.0% |
| Lower LR | 1 | 2.3% | 25.0% | 48.3% | 93 | 143 | 30.3% |
| Random 10% | 0 | 27.3% | 25.0% | 52.0% | 100 | 141 | 34.3% |
| Random 30% | 3 | 17.0% | 25.0% | 46.3% | 87 | 134 | 33.0% |

No fixed L6 reader met the planned retention criterion of 80% or better, within ten points of its taught score or higher, and at least ten points above its score on P1. Ordinary and both random-update readers always chose Right. Lower LR chose Down 158 times and Right 22 times. The native models made different mistakes. Ordinary clicked prematurely on 152 boards and Lower LR on 168.

Only **Random 10%** met the separate criterion for refitting, beating both P1 and vision alone by at least ten points and exceeding the best shuffle. It cleared the vision threshold exactly. Its net gains over vision were four correct Up, zero Down, four Left and six Right. The net gain on Up accounts for 6.7 of the ten points. One fewer correct case would have missed the threshold. This is weak evidence of an advantage in one sequence. The model itself scored zero clicks.

## How quickly did the gap appear and close?

Each cell shows **fixed / refitted** balanced L6 accuracy in percent. Away counts updates since switching to Discs. Return counts new cursor demonstrations following both motion worlds.

| Stage | Ordinary | Lower LR | Random 10% | Random 30% |
| --- | ---: | ---: | ---: | ---: |
| End of teaching | 100 / 100 | 98.3 / 98.3 | 97.7 / 97.7 | 96.7 / 96.7 |
| Away 32 | 42 / 98 | 94.3 / 96.3 | 90.3 / 92.3 | 81.3 / 95.7 |
| Away 500 | 26.7 / 94 | 79 / 89.3 | 38.3 / 80.7 | 25 / 90 |
| Away 100k | 25 / 41 | 25 / 70 | 25 / 64.3 | 25 / 60.3 |
| Return 500 | 25 / 41.7 | 25 / 70.7 | 25 / 57.3 | 25 / 51.3 |
| Return 2k | 25.3 / 66.3 | 91 / 95.3 | 54.3 / 82 | 83 / 89.7 |
| Return 6k | 100 / 100 | 96.7 / 95 | 91.7 / 93.3 | 98.3 / 98.3 |
| Return 12k | 100 / 100 | 99.7 / 98 | 96.7 / 96 | 98.3 / 98.3 |

The short Fresh branch began from Ordinary's taught weights and optimizer. It waited for a full Discs window before updating. At 32 updates away, fixed L6 scored 90.3% for Fresh versus 42% for Ordinary. Refitting gave 97.7% and 98%. At 500 updates fixed L6 had fallen to 32.3% for Fresh and 26.7% for Ordinary. Waiting delayed the loss. Fresh saw 31 more frames at equal update counts.

On return, Lower LR recovered 91% with its original classifier and clicked 175 targets after 2k demonstrations. Ordinary needed more practice. By 6k all four original L6 classifiers worked again. The Transformer had resumed learning from demonstrations in vm-00411, so this recovery could involve relearning.

## What the diagnostic can establish

The early gap is consistent with the mapping from activations to commands changing while much of the first-move information remains accessible. Even a shift in the mean activation could break a fixed classifier. Later, refitting on the same number of examples recovers far less. This makes a permanent, easily readable direction signal unlikely at the sampled tokens. We cannot infer erasure elsewhere or infer that a newly trained classifier recovered the original strategy. It can learn some of the rule from the visible board geometry.

This is one sequence per update method. We reused starts across checks and inspected several layers. The cutoffs are descriptive. The shuffled controls illustrate what random labels can produce on these features. They give no guarantee of generalization to other seeds or tasks. The separate game scores come from the parent study. We did not test whether a classifier could improve a trajectory.

## Method and reproduction

- [Capture](../dev/movecheck.py) used the [original Transformer](../dev/latent_wm.py), [frozen vision](../00222-duration/README.md) and [square reader](../dev/square_world.py). On each of six blocks we flattened four 192-value tokens in the top row of the first forecast grid. Additional inputs were the final normalized tokens, the complete 1,024-value last visual code and the five mean square brightnesses. We checked the weights before and after inference.
- [Fitting](../dev/movecheck_fit.py) used 57 boards per direction drawn from eligible demonstration pairs with seed 42701. All 228 occurred during teaching. None of the 180 test pairs appeared during teaching or return practice. Each four-output ridge fit centered the fitting features, with an unpenalized intercept and penalty 0.001 times total centered feature energy, or one at zero energy. Exact score ties use Up, Down, Left, Right order. The 32 permutations used seed 42702, shared across comparisons. No test examples entered fitting or centering.
- [Independent extraction](../dev/movecheck_features.py) reconstructed all 408 boards and all features at each of 61 checks. It matched the original command patches and first actions for all 10,980 held-out decisions and two complete forecast examples per check. [Independent scoring](../dev/movecheck_stats.py) verified coefficients, predictions, controls, metrics and thresholds. The closed exam stayed sealed.
- [Viewer and video](../dev/movecheck_media.py) use the stored predictions. The viewer runs offline and includes the full confusion matrices. The archive also contains the fitting split, activations, classifier weights, controls and source manifests.

From this directory, with the original RTX 3090 as card 0, the project CPU and GPU environments and the vm-00222 and vm-00411 archives available, run the following in a clean checkout. Set `DATA` to the parent of the experiment archives if they live elsewhere.

```bash
export OUT="$(mktemp -d)"
make test run EVAL_CARD=0
```

A clean export of `exp/vm-00412` matched the source manifest and passed 57 tests. We checked the reproduction commands. Starting from the saved vm-00411 weights, the export reproduced every activation file, fitted classifier, prediction, score, chart, viewer and video byte for byte. It did not repeat vm-00411 training.

## Next

Test the simplest explanation for the early gap. Keep the taught classifier slopes fixed. Estimate only a new mean activation from unlabeled boards and compare that correction with the fixed and fully refitted classifiers at 32, 500, 10k and 200k updates away. If this recovers direction, we have a way to compensate for some forgetting without storing labeled demonstrations. A separate test would still need to show that the model can navigate and click.
