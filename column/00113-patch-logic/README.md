# c/00113 · Can tiny attention cells pass a visual distinction to another plane?

**Complete · 2026-12-28** · Source `c/00113` (`448f3768`) · [Registered plan](../tasks/00104-patch-logic.md) (`52491dc6`) · [Runner](../dev/patch_logic.py) · [Makefile](Makefile)

**Yes, with supplied connections.** A pair of tiny cells with **920
trainable numbers in total** learned to tell whether distant striped
markers differed. Both starts got **7,680/7,680** held side comparisons,
**1,920/1,920** complete images and **3,840/3,840** extra diagonal
comparisons right. Replacing the second input cut every route to **50%**.

A learned linear patch projection with the same nonlinear receiver also
finished perfectly. The strongest reason to try the two attention cells
again is how quickly the contrast initialization worked. At 64 updates
both starts were perfect. Starting those queries at random gave exactly
half correct on both. Two runs on clean synthetic markers leave open how
well that advantage carries over.

[Flip any marker and inspect each patch](/home/user/data/research/column/exp_00113/001_patch_logic/comparison.html) · [Counts and costs](/home/user/data/research/column/exp_00113/001_patch_logic/summary.json) · [Reconstruction and channel ranges](/home/user/data/research/column/exp_00113/001_patch_logic/run_verified.json)

## What the first plane writes

A 40 × 40 grayscale image has four markers. Each has two white rows
above two black rows, or the reverse. The target on each side of the
square is XOR of its two marker bits. No individual patch can see both.
[C109](../00109-recombine-detectors/README.md) studied frozen detectors
with supplied raw pairs. Here the learned values start at pixels. The
two stages train together by backpropagation on four side labels per
image. Neither receives a label for a single marker.

| Stage | Inputs per call | Calls per image | Output | Shared parameters |
|---|---|---:|---|---:|
| Sender | 256 pixel tokens in a 16 × 16 window | 16 | 4 × 4 plane of three-vectors | 467 |
| Receiver | Eight vectors from two 2 × 2 quadrants | 4 | One logit per side | 453 |

Each cell starts from a learned six-number state. Twice, compute two
three-number queries from the state, use dot-product softmax attention
over its input tokens, project the concatenated reads and add to the
state. Add a 6 → 10 → 6 ReLU network and repeat with new weights.
A linear output publishes the result. These are single-state
cross-attention blocks. Each pixel serves as a key and value. There is
no 256 × 256 pixel self-attention matrix. The ordinary four-side pass
computes 16,384 sender and 128 receiver attention scores per image.

Pixel keys are intensity and local x and y centered at 7.5 and divided
by eight for the coordinates. Values use the same coordinates and
intensity divided by 16. **Contrast** starts the first query biases at
+5 and −5 on intensity and zero on coordinates. Both can change.
**Random** changes only those six starting biases. **Linear** replaces
the sender with one affine 256 → 3 map (771 parameters, 1,224 total).
The receiver uses the messages directly as keys and values. Its initial
weights, images and label budget match across arms within each start.

## Why two markers are necessary

A 4 × 4 marker moves inside an 8 × 8 tile with top left at 8 or 24 on
each axis. The 16 × 16 windows start at 0, 8, 16 and 24. Exactly four
windows fully contain each marker. Every window contains only one.
A scene holds the four positions and one uniform noise field in
[−0.1, 0.1] fixed while cycling through **all 16 assignments** of the
four markers. Marker pixels have intensity ±1.

Each possible second marker occurs equally often with a fixed first
one. For every side or diagonal, **Broken** reads the first quadrant and
another quadrant unrelated to the missing operand in the same image.
Flipping that operand leaves every visible input unchanged and reverses
the target. A deterministic reader must therefore score exactly half.
This control detects leaks or a scoring error. It cannot distinguish
among successful two-input strategies.

Train on even sums of marker offsets and test on odd sums, separately
for every marker. Each held set has 120 new scenes, with each of 12
held placements appearing ten times per corner. All truth assignments
are familiar. The 16 images in a scene share a background, and the four
side answers have even parity. These counts describe coverage of a finite test. Treat the answers
within each scene as correlated.

## Setup and admission

An incomplete [first reference slicer](/home/user/data/research/column/exp_00113/000_incomplete_reference/setup.log)
stopped before scoring with 9 versus 16 windows. Adding the omitted
start at 24 on both axes fixed the check. We repeated the entire setup
under the [original rules](../tasks/00104-patch-logic.json). All 30 shared
and six [fixture tests](../dev/test_patch_logic.py) passed.

Use a known setting of the exact network. With query biases ±8, write
the difference between vertical centers of light and dark. The next
cell uses two ReLUs to take the absolute mean and calls it different
below 1/8. On 26 even and 24 odd setup scenes, every allowed position
occurred twice per corner. All **12,800** local messages retained the
right sign. Every ordered marker pair on all six routes was correct
(104 or 96 images per group). All **4,800** answers responded correctly
to the one-marker interventions across the four possible flips.
Every damaged route scored half. Each pixel slice and label matched
direct decoding. These static images have no action or time axis.
All [46 checks](/home/user/data/research/column/exp_00113/001_patch_logic/evidence.json)
passed before [admission](/home/user/data/research/column/exp_00113/001_patch_logic/admit.log).
The known weights never entered training.

## What changed with practice

Fresh weights, 768 Adam updates at 0.005, four scenes per update,
binary cross-entropy on the four sides. Each run saw 49,152 images
and scored 196,608 guesses before updating. Every checkpoint used the
same frozen 1,920 held images within a start. The first four numeric
columns count correct sides out of 7,680. Live errors were accumulated
on the training stream. Time includes the held checks.

| Start and sender | 0 | 64 | 256 | 768 | Live errors | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| 11301 Contrast | 3,412 | 7,680 | 7,680 | 7,680 | 5,992 | 10.14 |
| 11301 Random | 3,840 | 3,840 | 7,680 | 7,680 | 29,324 | 9.01 |
| 11301 Linear | 3,916 | 3,984 | 7,680 | 7,680 | 20,004 | 5.73 |
| 11302 Contrast | 3,644 | 7,680 | 7,680 | 7,680 | 2,940 | 9.52 |
| 11302 Random | 3,840 | 3,840 | 7,564 | 7,680 | 27,824 | 9.56 |
| 11302 Linear | 3,888 | 7,680 | 7,680 | 7,680 | 1,144 | 5.94 |

The fixed primary test required Contrast on both starts to exceed or
meet 99% side accuracy, 96% whole-image accuracy and 95% on each of
16 side × ordered pair groups at 768, with broken sides at exactly
50%. **Every arm met all four criteria**. Even the weakest final group
was 480/480. The same frozen cells compared the two untrained diagonals
without errors in every run. The diagonal check varies the supplied
endpoints. It uses the same XOR and the same messages as the side task.

The first channel alone had disjoint held ranges for the two marker
orders in both Contrast runs. In 11301 white-first gave 21.50–26.13
and black-first 11.02–15.46. In 11302 those ranges were 3.73–6.22
and −2.95 to −2.19. Each range covers 15,360 patch calls with many
repetitions. This observation after fitting explains why the plane
is readable. It does not establish that the receiver needs all three
channels, all four views or even overlap.

Linear used more weights but less measured time. It made fewer live
errors than Contrast on 11302 and more on 11301. Recorded peak CUDA
allocation was 98,931,200 bytes for either attention sender and
83,501,568 for Linear. Adam stored 1,878 or 2,469 scalars including
step counters. The elapsed times include data generation for training
batches and the extra evaluation routes. They are single measurements
on an RTX 3090.

## Verification and limits

The [separate NumPy implementation](../dev/check_patch_logic.py) regenerated
the scenes, checked pose separation, verified the initial weight matches
and rescored the saved decisions at all four checkpoints. A double
precision reconstruction from each final weight archive agreed on the
sign of **all 138,240 logits** across six fits and twelve routes. The
largest logit discrepancy was 0.000181 or less. Separate implementation
by the same author, with no independent retraining. The [offline replay](../dev/patch_logic_view.py)
uses saved predictions. In a local browser all six fits showed exactly
four changed messages on a northwest flip and an error when given
damaged wiring. [Browser checks](/home/user/data/research/column/exp_00113/001_patch_logic/browser.log)
covered widths from 320 to 1,280 pixels without external requests.

This answers a feasibility question about one supervised visual relation.
The layout, grouping, number of markers, clean contrast, and routing were
supplied. The test establishes neither general reasoning nor a need for
attention in the sender. A proposed follow-up would give each reader an image cue
that chooses its endpoints. Balance the target for each cue and compare
learned routing to fixed, oracle and scrambled connections.

## Reproduce

Use the column virtual environment with [these versions and source digest](/home/user/data/research/column/exp_00113/001_patch_logic/run.json).
The runner uses CUDA device 0 in PCI bus order, FP32 and deterministic
PyTorch algorithms. The two starting seeds use training streams 21301
and 21302 and held streams 31301 and 31302. Setup seed 11300 is separate.
The [run log](/home/user/data/research/column/exp_00113/001_patch_logic/run.log)
and [final checks](/home/user/data/research/column/exp_00113/001_patch_logic/test-final.log)
sit beside the saved weights and per-image predictions.

From this directory, `make test verify view` checks the existing archive
and rebuilds the replay. For an authorized new reproduction, set
`OUT` to a fresh directory, run `make setup`, and admit that evidence
with the [lab procedure](../../LAB.md#admit-one-proposal) before
`make run verify view` with the same `OUT`. The runner rejects setup
changes and previously used training paths.
