# F442 · Can two saved writers protect unpracticed formats?

[F403](../00403-subword-generations/README.md) lost 199 formerly
correct original messages after practicing only the latest writer.
Keeping the first instead lost 19. In
[F411](../00411-subword-pairpractice/README.md) practicing both
kept three generations readable. The next changes introduce
writers that no longer fit inside a two-snapshot budget.
Is the first and most recent pair enough, or is it worth rotating
all previous writers through those two slots?

## Four independent paths from the same checkpoint

Call F354 Split G0, F396 Practice G1 and F411 Pair G2. Retain their
actual immutable messages on the same 2,048 open report passages.
Start each path from G2 including the teacher and keep training
for three stages of 6,000 updates, producing G3, G4 and G5.
At each stage practice on altered **current** text as in F411.
Each update encodes two halves of 16 blocks each with the chosen
frozen writers and applies the same live decoder to all 32 roots.

* **First** uses G0 on both halves.
* **Latest** uses the immediately preceding writer on both halves.
* **Bookends** uses G0 and the preceding writer.
* **Rotate** loads two distinct old writers for each 100 updates.
  Cycle through every unordered pair in a seeded shuffled order,
  reversing the orientation on alternating cycles. Each earlier
  writer receives the same number of blocks on each side per stage.
  Use seed 44230 plus the new generation number.

Except for the practice source the four paths have identical
training rules, batch order and learning rates. The two single
writer controls still encode two halves. Only Rotate needs every
earlier snapshot in storage. Keep at most two frozen practice trees
active in all cases. Distinguish practice storage, total archived
checkpoints for evaluation, live model size, bytes per payload
and peak GPU memory. Verify a real writer swap inside the training
graph. A stale cached writer would invalidate the rotation.

## Training stream

Use only the F257 TinyStories training stream for updates. Keep
288,000 distinct 128-subword windows within stories, ordered by
random proposals with seed 4421. Exclude any shared token position
with the 64-ID F354 training windows, the 128-ID F396 and F411
extensions, and every earlier window in this new stream. Report
even nonadjacent overlaps. Count position overlap with the
earlier F259 and F314 pretraining schedules separately. Stories
and repeated strings can recur even without shared positions.

Use 16 windows per update, as 32 halves of 64. Draw eight positions
per half without replacement by sorting uniform FP32 draws. Replace
them with independent uniform vocabulary IDs, seed 4422. The live
tree copies this altered text. On clean text, weight the 16-ID and
32-ID ordering forecasts equally with F411's original moving teacher.
Add 0.25 times the practice read loss on the altered blocks. Use the
same optimizer and clipping, a fresh optimizer at each boundary,
peak learning rate 0.00005, 256 warmup steps and cosine decay to
one tenth of peak over the shorter stage. Stage length is below
F411's 12,288 to fit three changes across four paths. No archived
messages, version labels or report inputs in the loss. No closed
exam access.

## Qualification before spending the training budget

Reconstruct training schedules, chronology tasks and F411 archive
inputs. Verify all code, model, stream and root fingerprints used
here. Require a G2 replay on the 4090 before training. The previous
measurements used a 3090. Measure the actual G2 starts and use them
as the reference for this comparison. Require whole-record and
touching-order rates within one percentage point of the archived
G2 scores and at least 98% agreement on the binary outcomes of
each panel. Require the original three read rates above 85% and
the two touching order rates above their 45% and 40% floors.
Check a shifted-address control below 5% and random order scores
below 10%. Verify immutable old roots, disjoint new windows, all
four assignments, fresh optimizer state, altered span recovery,
practice loss against independent calculations, live gradients
and teacher updates. Check both half-batch isolation and rotation
under the captured step. Stop if a prerequisite fails.

During training check validation at 0, 512, 2,048, 4,096 and 6,000.
Stop a path as negative if both 2,048 and 4,096 validation token
accuracies are below 90%, as in F411. Record numerical failures
and stop. Preserve checkpoints at stage boundaries. Allow 100
minutes for the full training and scoring process on GPU 1 and
20 minutes each for qualification and verification. The 230-minute
lab window includes waiting for the GPU and documentation.

## Decisions across dates

At step zero and each stage boundary evaluate all existing archives
and write one fresh G3, G4 or G5 archive per path. For G0, G1 and
G2 compare each 64-ID exact read against the step-zero read on that
same immutable packet. For new generations compare against the
same path's first read of its fresh packet. Track lost and repaired
passages, token accuracy, worst writing date and first point failure.
The later archives reflect both learning and writing differences
between paths. Measure touching order for the same 8,192 stories
and both piece sizes at each boundary, always relative to G2.
Use the same exhaustive four-piece solver as F411.

A path must complete every stage and pass F411's durability screen
at each boundary. Require every archive at least 85% exact and
each old archive within five points of its reference. Require
at least 45% exact order on touching 16-ID and 40% on touching
32-ID pieces, also within five points of the step-zero rates.
Require the lower 95% endpoint of every retention change above
−5 points. Record a point miss as negative and an interval-only
miss as inconclusive. Score all four paths even if the controls
fail. Losing old records alone need not stop training.

**Primary decision.** Require Bookends to pass that screen.
In addition, for each of the two shared intermediate archives G1
and G2, require final Bookends reads within two points of Rotate
including the paired lower endpoint. This uses F411's two-point
comparison margin. These archives are held fixed across all paths
and receive less practice in Bookends. Also report the comparison
to First and Latest, and absolute rates on G3 to G5. If Rotate
cannot finish, report the comparative claim as unresolved. Evaluate
the absolute outcomes separately. The primary test asks whether two
earlier snapshots suffice on this stream. It cannot guarantee
indefinite retention.

Use 5,000 paired percentile bootstrap draws of records or order
examples with seeds 4423 and 4424. Keep the stages and paths
paired for the same items. Conditions share examples and training.
These are descriptive intervals conditional on this stream and
open evaluation panels. They capture no training seed variation.
The archive contains known addresses. A separate test would be
needed to assess actual retrieval and next-word utility.

Log losses, stage inputs, writer assignments and checksums, actual
model checkpoints, roots, decoded token IDs and order scores.
Re-evaluate from checkpoints in a new process without retraining.
Verify all changes, assignment counts, overlap, losses, read rates,
order decisions and intervals separately on CPU.
