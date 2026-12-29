# c/00116 · Can a third reader use two frozen visual comparisons?

**Complete · 2026-12-29** · Source `c/00116` (`be89dbaa`) · [Plan](../tasks/00107-recursive-reuse.md) (`7f588aa2`) · [Runner](../dev/recursive_reuse.py) · [Makefile](Makefile)

**Yes, with an early advantage from freezing the visual selector.**
A new 467-parameter attention cell learned which of two boards
showed a disagreement, or whether the two comparisons agreed. At
48 updates both starts solved **73,728/73,728** answers on withheld
request pairings. Relearning which symbols point where gave 47.20%
and 49.61%. Giving the same new reader a wrong connection gave 50%.
At 240 updates relearning caught up on both starts.

Continuing to train the fitted selector alongside the new cell
lost the skill on 11601. By the first checkpoint after 24 updates, both
boards used the bottom pair for every question. The upper reader
said *equal* every time. The other start kept the skill.

[Flip markers, change requests and inspect both planes offline](/home/user/data/research/column/exp_00116/001_recursive_reuse/comparison.html) · [Counts and costs](/home/user/data/research/column/exp_00116/001_recursive_reuse/summary.json) · [Independent audit](/home/user/data/research/column/exp_00116/001_recursive_reuse/run_verified.json)

## What reached the third reader?

Two independent 40 × 40 boards each have four striped markers.
A shared [C113](../00113-patch-logic/README.md) sender reads
16 × 16 patches at stride eight and writes a 4 × 4 plane of
three-number vectors. A [C115](../00115-all-endpoints/README.md)
selector reads a pair of symbol tiles on each board and scores
12 ordered pairs of corners. The frozen C113 receiver compares
four vectors from each selected corner. It emits a signed message,
`tanh(logit / 8)`, positive when the markers differ.

Give the upper cell only (message, −1, 1) for A and (message, +1, 1)
for B. Each of two layers has two attention heads, a six-number
state and a small feed-forward network. Three output logits predict
the class. The arguments have distinct roles.

| A's markers | B's markers | Required answer |
|---|---|---|
| Same | Same | Equal |
| Same | Different | B only |
| Different | Same | A only |
| Different | Different | Equal |

Within each paired scene, cross all 16 assignments on A with all
16 on B. Each row of this table occurs 64 times. An always-equal
answer and even the best answer given only one comparison both
score 50%. The upper reader sees no corner, symbol, pixel, assignment
index or lower label.

## What was withheld?

Each board can request the top or bottom, left or right, or either
diagonal. The two requests in each of these three families have
disjoint corners. Practice the 24 ordered combinations where A and
B ask about **different** families. In ten shuffled rounds, each
combination appears once per round on a new paired scene. Each
individual request appears 40 times per role. Responses to the
12 same-family combinations never supervise the model.

Evaluation uses 24 fresh paired scenes per start. Marker and symbol
offsets sum to even numbers during practice and odd numbers during
evaluation. Each held position occurs twice for each marker and tile.
For each start there are 288 withheld and 576 practiced request tables
of 256 answers each. These counts share scenes, tiles, lower outputs
and weights. They are exhaustive within the sampled scenes. They
do not constitute independent trials.

## Matched practice

Use starts 11601 and 11602 with the corresponding C115 symbol keys,
initial and final All selector archives and C113 backbones. Contrast
is primary. Linear replaces the lower attention sender with its
trained linear control. Both always keep the lower sender and
comparison receiver frozen.

| Arm | Selector start | Updated weights |
|---|---|---|
| Reuse | C115 at 512 | Upper cell only |
| Shuffle | Same, with A redirected to the complementary pair | Upper cell only |
| Relearn | C115 at 0 | Selector and upper cell |
| Continue | C115 at 512 | Selector and upper cell |

Use the same fresh upper weights within each start. Adam at 0.005
gets one new paired scene per update with 256 final answers for a
single requested combination. For each board, softmax the 12 ordered
route scores and sum the two orders of each pair. Compute the upper
class probabilities for all 36 candidate combinations and weight
them by the product of the two route distributions. Shuffle permutes
A's distribution before this operation. Minimize the negative log of
the marginal probability of the given answer.

For every scored example, commit to the highest scoring **ordered**
route on each board and one upper class. The same individual pairs
and all 36 candidate combinations are available in practice. The
held condition concerns which combinations were requested and
supervised together.

## Qualification before training

All [186 checks](/home/user/data/research/column/exp_00116/001_recursive_reuse/evidence.json)
passed on 26 even and 24 odd pilot scenes across both roles, starts
and senders. Each pose appeared twice. Every marker survived in all
four patches in its group, every individual symbol and ordered route
was correct, and every comparison retained the required sign. The
minimum absolute signal was 0.8274 against a required 0.6.

A known setting of the exact upper cell uses opposite role biases
to read A and B, forms their difference d and outputs (−d, 1, d).
It got all 1,843,200 answers and all exchanged-role targets right,
including every request and lower outcome subgroup. Exchanging
either single request for its complement changed every required
answer and preserved every other answer. Scored against the original
answers this gave 50%, as did always answering equal. At uniform
route weights the largest discrepancy between the marginal and
direct average was 3.34 × 10⁻¹⁶ or less, below 10⁻⁵. The independent
[setup reconstruction](/home/user/data/research/column/exp_00116/001_recursive_reuse/setup_verified.json)
and lab admission both passed.

## Results

### Withheld accuracy over practice

Each cell gives the percentage of all 73,728 withheld answers.
These are the two Contrast starts. Step 0 precedes new training.

| Start | Arm | 0 | 24 | 48 | 120 | 240 |
|---|---|---:|---:|---:|---:|---:|
| 11601 | Reuse | 25 | 74.91 | **100** | 100 | 100 |
| | Shuffle | 25 | 50 | 50 | 50 | 50 |
| | Relearn | 25 | 50 | 47.20 | 50.13 | 100 |
| | Continue | 25 | 50 | 50 | 50 | 50 |
| 11602 | Reuse | 50 | 75 | **100** | 100 | 100 |
| | Shuffle | 50 | 50 | 50 | 50 | 50 |
| | Relearn | 50 | 50 | 49.61 | 71.44 | 100 |
| | Continue | 50 | 75 | 100 | 100 | 100 |

At 48 Reuse cleared the registered ≥95% requirement and beat both
Shuffle and Relearn by ≥10 percentage points in each start. It
gained 36,864 correct answers over Shuffle in each and 38,928 and
37,152 over Relearn. The new reader already had **12,288 final
labels** at this point. Both starts needed feedback.

### Both operands available versus all cases

A table is representable if both unordered routes are correct.
Otherwise a required marker is absent. The verifier flipped one
missing marker for every wrong route and confirmed that its
selected continuous value stayed identical while the requested
comparison reversed. Reversing the order of a correct pair preserves
the comparison, so ordered route accuracy is a separate measurement.

At 48 the denominators for all cases are 73,728 withheld and 147,456
practiced. Counts after the slash in the representable columns
are the actual number of eligible answers. A dash means none qualified.

| Contrast | Withheld correct | Representable | Practiced correct | Representable |
|---|---:|---:|---:|---:|
| Reuse, both starts separately | 73,728 | 73,728 / 73,728 | 147,456 | 147,456 / 147,456 |
| Shuffle, both | 36,864 | — | 73,728 | — |
| Relearn 11601 | 34,800 | 4,032 / 5,376 | 67,728 | 576 / 768 |
| Relearn 11602 | 36,576 | 8,448 / 8,448 | 71,616 | 12,800 / 12,800 |
| Continue 11601 | 36,864 | 3,072 / 6,144 | 73,728 | — |
| Continue 11602 | 73,728 | 73,728 / 73,728 | 147,456 | 147,456 / 147,456 |

At 240 all columns stayed the same except Relearn, which matched
Reuse in both starts. At 48, Relearn on 11602 already solved all
33 representable withheld tables, yet scored under half across
the full set. On 11601 it still made errors even with both inputs.

### Routes and interventions

At both 48 and 240 Reuse passed every registered final criterion
in both starts on both senders. Each board got 96/96 addresses
and 144/144 ordered routes right. Both split scores and role-swap
scores were 100% against 99% required. All 288 withheld and 576
practiced tables were perfect against 96% required. The worst
request pair × ordered lower outcome was 1,536/1,536 against 95%.

Replacing a request with its complement changed the actual unordered
route in 144/144 cases on each board. It changed the upper answer
on all 36,864 required withheld changes and all 73,728 required
practiced changes per side, preserving the same numbers of stable
answers. Both rates exceeded 98%. Accuracy on the original labels
fell to exactly 50% against a required 48–52%. Swapping the two
messages also left exactly half of the original labels correct.

For Continue on 11601 only 48/192 single addresses and 48/288
ordered routes remained correct at 240. Both boards selected the
bottom two corners in one order or the other across all 288 requests.
Complementing the request never changed the selected pair. The
upper answer was equal on all 221,184 examples. Relearn eventually
recovered despite starting from the initial selector. These two
starts show that jointly updating an already fitted selector can
destroy its routing. They do not explain the difference between
starts.

### Linear and practice costs

Linear repeated both decisions. At 48 and 240 Reuse and Shuffle
had the same totals as Contrast. Continue again lost 11601 and
solved 11602. At 48 Relearn matched Contrast on 11601. On 11602
it got 36,416 withheld and 71,296 practiced answers right, including
all 8,192 and 12,288 eligible ones. At 240 Relearn passed all
criteria on both starts. An attention sender was unnecessary here.

| Arm | Contrast mistakes 11601 / 11602 | Linear mistakes 11601 / 11602 | Fit CPU seconds across four fits |
|---|---:|---:|---:|
| Reuse | 3,328 / 3,072 | 3,136 / 3,232 | 17.21 |
| Shuffle | 30,928 / 30,720 | 30,880 / 30,720 | 17.10 |
| Relearn | 25,408 / 14,880 | 26,180 / 15,184 | 18.74 |
| Continue | 31,120 / 3,136 | 31,120 / 3,264 | 18.77 |

The table counts hard errors before each update across 61,440
answers per fit. Per 240 updates each arm uses 122,880 patch
evaluations and 46,080 comparison evaluations, computed once
and shared across arms on the same start and sender. Each fit
adds 960 tile evaluations and 2,211,840 upper calls. At 48 these
counts are one fifth as large. Exposure and forward calls match.
Backpropagation and prior training costs differ.

Both boards share 920 frozen lower parameters on Contrast or
1,224 on Linear. The selector has 474. With the new reader this
gives 1,861 or 2,165 total parameters. Reuse and Shuffle train 467
and store 953 Adam state scalars. Relearn and Continue train 941
and store 1,920. State includes two moment arrays per parameter
and one step counter per tensor. The complete comparison took
104.39 CPU seconds and 185.88 wall seconds on one CPU thread,
including the cached lower calls, archiving and held evaluation.

## Limits and next test

This is one additional level of composition on a small synthetic
task with explicit roles and shared lower weights. The two scalar
inputs already encode the needed bits. Even a linear three-logit
readout of their difference suffices with the observed separation.
The experiment supports reuse under these conditions. It leaves
open whether a learned interface can support a more demanding rule,
a new cue alphabet, or several additional levels.

A follow-up could freeze the selector for the first 48 updates and
then let it learn alongside the trained upper reader. Compare
against continued freezing and immediate updating on the same new
starts. Check all address and complement controls before attributing
any loss to the upper computation.

## Reproduction

The [independent NumPy checker](../dev/check_recursive_reuse.py)
reconstructed both streams from their seeds, the pictures, the
visual path and the upper decisions. It matched all 3,840 pre-update
route pairs, hard score counts and loss values across 983,040
training answers. It also matched 17,694,720 held decisions and
their exchanged-role decisions individually and verified 8,223
missing-marker counterexamples. It checks the saved sequence of
weights and scores without replaying Adam. The CPU run used Python
3.12.3, PyTorch 2.10.0 and NumPy 2.4.3. It promoted the original
weights to float64 and kept that precision for all models. See the [recorded software and hashes](/home/user/data/research/column/exp_00116/001_recursive_reuse/run.json).

From this directory, `make test verify view` checks the saved run and
builds the [offline replay](../dev/recursive_reuse_view.py). The
57 shared and experiment tests include [six C116 fixtures](../dev/test_recursive_reuse.py).
The page uses all held boards and archived upper weights, recomputes
attention on demand and checks each displayed decision against its
stored class. A local Chromium check covered 5,760 displayed choices
and widths from 320 to 1,280 pixels. The display rounds pixel
intensities and plane cells.
The model consumes the original values.

For a separately authorized repeat use the archived C113 and C115
weights specified in the [admission file](../tasks/00107-recursive-reuse.json).
Set the same fresh absolute `OUT` path for each make invocation.
Run `make setup`, use its independently checked `evidence.json` for
lab admission, then `make run verify view`. The runner rejects
existing setup directories and runs. The closed exam stayed sealed.
