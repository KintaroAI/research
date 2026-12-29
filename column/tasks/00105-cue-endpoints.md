# 00105 · Can a visual request teach a tiny cell which patches to compare?

**29 December 2026** · [C114](../00114-cue-endpoints/README.md) · [Admission rules](00105-cue-endpoints.json)

[C113](../00113-patch-logic/README.md) gave the receiver the intended
pair. [C109](../00109-recombine-detectors/README.md) learned connections
from correctness bits on new tasks. Try learning the addresses of two
pictured symbols using only the answer to the comparison. If successful,
test whether the outputs can be used again in a deeper circuit.

## What is frozen and what can learn

Pin C113's final Contrast and Linear sender and receiver weights for
starts 11301 and 11302. The [specification](00105-cue-endpoints.json)
records all four digests. Freeze all these weights. Keep the 40 × 40
noisy image, four two-tone markers, 16 overlapping windows, three-number
messages and 2 × 2 window groups. Render all 16 assignments per scene.

Each request contains two separate 16 × 16 cue tiles. Each shows a
4 × 4 black and white stripe symbol with its white half above, below,
left or right (0 to 3). Use an independent uniform [−0.1, 0.1] noise
background and top left (4+y, 4+x) per symbol per scene, x,y from 0 to
4. Request the NW, NE, SW and SE groups with symbols 2,0,3,1 on start
11401 and 3,2,0,1 on 11402. This key is available to the renderer and
evaluator only. The 40 × 40 image remains byte-identical across requests.
Every scene uses the same four tiles across all 16 marker assignments.

Train a single C113-style cell (474 parameters) shared across both cue
positions. Initialize the two first query biases to ±5 on intensity, all
other settings as in C113 Contrast. Each tile produces four address
scores. The score for a distinct ordered pair is the sum of its two
address scores. The selector gets only tile pixels, no scene, endpoint
labels, identity codes, truth assignments, row indices or hidden answers.
Within each start use identical initial cue weights, streams and budgets
for both frozen backbones. Contrast is primary. Linear controls whether
the approach needs the attention sender.

## Training and transfer

Practice both request orders for top, bottom, left and right on every
image. Use the supplied candidate list of eight ordered sides. Evaluate
the four frozen unordered side comparisons once per image and marginalize
their predicted answer probabilities over the selector's softmax on the
eight routes. Minimize binary negative log likelihood on the requested
XOR alone. Score each pre-update hard route before changing weights.
No diagonal comparison, request or label during fitting. This pays for
all four candidate calls during practice and supplies the choice set.
At test choose the highest scoring of all 12 distinct ordered pairs for
**every** request without a side/diagonal flag. Break ties in list order.
Pass only the two selected quadrants in C113's canonical order to the
frozen receiver for a hard prediction. Report ordered and unordered
routing separately from XOR, including the independent argmax of each
cue before requiring distinct addresses.

Train on even offset sums within every marker and cue, uniformly and
independently drawn. Use 512 Adam updates at 0.005 with four new scenes
per update. Each batch has 64 images × 8 requests. Model seeds 11401,
11402, marker seeds 21401, 21402 and cue seeds 41401, 41402. Save the
initial, 16, 64, 256 and 512 snapshots. Evaluate after fitting, without
adaptation, on 120 new scenes per start using marker seeds 31401, 31402
and cue seeds 51401, 51402. All offsets have odd sums, each of 12
placements ten times per marker or symbol. Evaluate all 12 requests on
each image. All marker assignments and individual symbols recur. The two
diagonal pairs are new combinations at the cue and routing stages.

## Controls, setup and stop

- **Oracle** uses a known setting of the actual cue cell. Intensity
  biases ±8 find the light and dark centers. Use their x and y differences
  and the correct key to choose addresses, then run the exact receiver.
- **Fixed** always reads the top edge. Its expected accuracy is 62.5%
  for sides and 50% for diagonals. Also give an image-only oracle the
  side/diagonal family and the best constant answer for each image.
  This generous cue-blind ceiling is 62.5% and 75% respectively.
- **Scrambled** exchanges top with bottom, left with right and one
  diagonal with the other, preserving both orders and cue frequencies.
  Read these exchanged tiles with the same selector but keep the original
  labels. Score separately when the requested answer changes and when
  it stays the same. A reader of only the request gets half by balance.

Before training run even (26) and odd (24) setup scenes with seeds 11400
for marker fields and 14400 for cue fields. Cover each pose twice per
object. Check all four messages per marker by C113's first channel
(white first above 18 or 0 for Contrast 11301 or 11302, below 0 for
both Linear). Decode every cue, validate ordered labels from raw pixels,
recover every route and XOR with Oracle, flip individual markers and
require the exact fixed, blind and scrambled controls. Check each
ordered pair × ordered input bits and the changes caused by exchanging
cues on identical images. Gate the worst subgroup with its smallest
sample count. Recheck after changes to data, representation, checkpoints,
wiring or scoring. Admit before training. Keep the closed exam sealed.

The decision uses 512 only and **both Contrast starts separately**.
On each request family require ≥99% hard answers and ≥99% ordered routes,
≥95% answers in every ordered route × input group (480 examples each),
≥99% standalone addresses across 480 tiles and ≥96% whole images with
all 12 answers correct. Each family must beat both Fixed and the blind
ceiling by at least 20 percentage points. Oracle must stay perfect.
Scrambling must reduce each family's accuracy to 48–52%. On requests
whose correct answer changes under the exchange, the learned output
must change ≥98% of the time in each family. These margins preserve
C113's near-exact target and rule out an image-only strategy even for
the two held pairs. A split across starts is inconclusive. Report
both backbones, failures and all checkpoints. No tuning.

One comparison, RTX 3090, one hour including preparation after lab start.
Stop on a failed prerequisite, leakage, disagreement with independent
reconstruction, completed comparison or the time limit.
