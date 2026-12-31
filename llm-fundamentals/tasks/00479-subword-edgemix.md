# F491 · Can one shared merge keep both depths?

[F487](../00487-subword-edgelevel/README.md) improved prediction
on four leaves using the same parent twice. At two leaves the
worst upper penalty against continuing short-only practice
was .01154, above the .01 goal. It did stay within .01 of
the original frozen model. Give one in four training cases
a short forecast instead of a deep one at the same total
number of examples, optimizer updates and predictions.
Then check two unfamiliar three-leaf arrangements. Do not
open the closed exam.

## Computation and schedule

Use the same frozen leaf compressor and Q4 messages and
the same initial parent and receiver as F487, before its
deeper training. Use exactly the original 4,096 batches of
256 windows, order, optimizer, rates and next-eight loss.
Use one forecast and one scored set of eight answers per
row. Each arm shares the same parent across all depths.
Keep F440, both language models and the original leaf
compressor frozen. Deliver 28 hard bits plus the latest
14 literal IDs in 28 bytes and 16 positions.

For each row, compute the two first-level Q4 messages.
On a short row, instead of passing this pair to the final
merge, pass the newest two **leaf** messages. Backpropagate
through only the selected inputs. This retains the same three
parent calls, hidden shapes, recipient calls, nominal operations
and scored target count as the F487 tree. Use the exact
same quantization, sign and residual rules.

For each update permute the first 128 batch indices and
mirror the selected subset into the second 128. Use PCG64
seed 4911. Keep selected rows paired with the row halfway
around the batch. Short rows stay identical in the matched
controls. Apply the duplicated-pair intervention in Latest
at both training and evaluation, and the older pair from
half a batch away in Broken during training only, as in F487.

* **Quarter** selects the first 32 permuted pairs for
  short practice, 64 rows total in each batch. Primary.
* **Repeat** repeats Quarter with independent assignment
  seed 4912. The data order and initial weights stay fixed.
* **Eighth** and **Half** take the first 16 or 64 pairs of
  the same permutation as Quarter to measure the tradeoff.

For each schedule fit the genuine, Latest and Broken arms.
The thirteenth fit **Omit** removes the Quarter short rows
from the objective and normalizes by 192 deep examples per
step. Its role is to check the effect of merely giving up
some longer practice. Report its smaller effective target
count. Match batch shapes and operations, setting those
rows' loss weights to zero.

All fits must save .02 on the separate 512 pilots over
whole-root displacement on both deep and short predictions
at steps 1,024 and 4,096. Stop for a failed training check,
nonfinite scores or campaign end. Use terminal weights only.

## Registered comparison

Use F487's identical three open panels of 8,192 stories
each, chronological 48-ID leaves A, B, C and D, recent
14 literal IDs and the next eight targets, scored before
each answer is supplied. Use the F487 target masks, donor
displacements, matched controls and bootstrap procedure.
Read actual serialized Q4 records at every merge before
scoring. Keep the exact fixed delivery format. Compare to
archived F487 Short, Tree, Direct and frozen two-leaf
outputs. Check Short on C and D and full recursion on all
four leaves after each fit.

For **Quarter** require all the following on every panel.

* Pass F487's full primary test. Save .01 overall against
  each of continued short-only practice, original frozen
  Short, matched Latest, matched Broken and replacing the
  older pair with a donor. Save .10 on Old against the
  practiced Short, matched Latest and pair displacement.
  Save .10 on First over replacing only the first leaf.
  Require strictly positive lower paired 95% bounds.
* Preserve short prediction with the same F487 test. Upper
  95% penalty below .01 against **each** of the unmodified
  frozen and continued-practice short references.
* Remain close at full depth. Require upper 95% penalty
  below .005 against F487 Tree and .01 against F487 Direct.

Apply the exact gates to Repeat, Eighth and Half separately.
Secondary schedules cannot rescue a primary miss. Distinguish
passing retention from **improving** short predictions. To
claim improvement require a positive lower paired bound
on savings over both F487 Tree's own shallow output and
Omit's shallow output in every panel. Report differences
in old repeats and New targets too. These retained tasks
are a comparison of practice schedules, without introducing
new stories or new initialization seeds.

## A new shape without additional practice

Independently test whether learning on two and four leaves
can also make use of an earlier leaf when three are available.
There is a single input, the last **three** leaves B, C and
D. Pair either B with C or C with D before the final merge.
The other leaf enters the final merge directly. Keep order
and compression identical. Neither bracket was a training
task. Compare both shapes separately for the unmodified
Soft28 parent, F487 Short and Tree, the four intact fits and
Omit. Never choose a shape based on answers or combine them.

Check raw 158 IDs against the most recent 110 and replacing
B with the donor's corresponding leaf. On the three-leaf
test define Earlier targets as in F487 First but use B only,
exclude C, D, literals, earlier answers and donor B, and
ignore A completely. Require .005 overall against 110,
.20 on at least 100 Earlier targets over both references,
with positive paired lower bounds before testing transfer.

For each architecture and shape assess an independent
transfer test. Require .005 overall and .10 on Earlier
against each of the same weights applied only to C and D,
continued short-only practice on C and D, and replacing B
with the donor leaf in that shape. Require positive paired
lower bounds on all three panels. Report the direct paired
difference between shapes. No transfer claim can change
the primary outcome.

## Verification

Use the F487 bootstrap seed 4872 and 5,000 draws of whole
donor pairs, preserving all eight predictions. Report negative
for point misses, inconclusive for interval-only misses and
success only if the gates pass. Treat multiple secondary
comparisons as exploratory.

Reproduce F487 training fingerprints, fixed Q4 bytes, Short,
Tree and Direct references, raw signals and Direct and Tree
evidence gates. Check the three-leaf task's raw lower bounds
independently. Verify routing, frozen weights, causality,
mirror pairs, no gradient for omitted rows, and all 13
disposable updates. Requalify failures before proceeding.
Recompute every reported output in a fresh process and
independently audit training parity, serialized records,
targets, intervals and decisions on CPU.
