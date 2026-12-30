# F373 · Share the same direction heads across two tree levels

[F371](../00371-subword-longpieces/README.md) used a 16-ID predictor
on 32-ID fragments. Test whether one pair of projections can read
both parent and child messages directly while the tree also learns
to copy. No explicit level input to the heads. The underlying
recursive writer still has its learned depth embeddings.

## Keep the evidence fixed

Continue [F354 Split](../00354-subword-relative/README.md) with
its original student and teacher. Sample 196,608 distinct starts
with NumPy PCG64 seed 3731 from F257 training text. Reject a
128-ID window containing a double newline, including a break
across subword boundaries. Single newlines remain so the training
can span paragraphs. Overlap is allowed. Keep all 128 IDs in the
same order for every condition.

Each update uses 16 windows. Give the copier the 32 consecutive
64-ID halves. Independently replace eight random positions per half
with uniform IDs using seed 3732. Apply the same mean readback
and child alignment losses as F354, on the altered text. Make a
second clean pass to compute all 128 individual 16-ID messages
and their 64 parents of 32 IDs for both student and teacher.
Use the same F354 search, previous and following heads at both
levels. At each level group four consecutive messages, and apply
the same symmetric in-batch neighbor loss with weight .1, adjacent
teacher cosine loss and correctly directed binary loss. Each target
sees just its own piece. Means are per level, giving 64 candidate
pairs at 16 and 32 pairs at 32. Longer spans therefore also change
the number of alternatives. Project neither the true parent nor
a neighboring child into a child's forecast.

Keep copying at weight one. Vary only the weights of the two clean
objectives. Evaluate both paths even if their contribution is zero.

* **Child** keeps only 16-ID forecasts and contrast.
* **Both** averages the two level losses.
* **Parent** keeps only 32-ID forecasts and contrast.

Use the same reset AdamW, clip and teacher update as F354, with
256 warmup steps, peak .00005 and cosine decay to .000005 over
12,288 steps. Fit Child, Both and Parent sequentially. No
checkpoint selection. Keep all finite results. Stop a fit if
both 2,048 and 4,096 updates restore under 90% of the validation
IDs. Keep the other fits. A stopped fit precludes success.

## Test direct reading before opening anything

Freeze each model and compare against the unchanged starting
weights. Use the F359 and F371 panels of four shuffled pieces.
Use only the student, standardized targets and identical
24-order enumeration with both forecasts. For each level test
touching pieces and gaps of 16. For the short pieces include
the sentence openings as well. For the long ones also test F371's
four alternative methods, including expanding or re-encoding the
messages. Record exact order, directed links, matched noun search,
64-ID recovery on fresh messages and reading old messages from
both F314 Eight and the starting Split. The old-message measure
is diagnostic. It is not an objective here.

Primary comparison on touching pieces, specified before fitting.

1. Both must reach 40% exact order using the closed 32-ID roots.
   It must exceed Child there by 15 percentage points or more
   and give a positive paired lower bound on the difference.
2. On 16-ID pieces Both must reach 45% exact order and stay
   within ten points of Child, including a paired lower 95%
   bound above −10 points. It must recover at least 85% of whole
   fresh 64-ID messages, and 95% of whole 32-ID pieces.
3. Compare Parent by the same rule independently. Also report
   Both versus Parent on both lengths. The spacing and sentence
   comparisons are diagnostics. No selection between outcomes.

Use F359's 5,000 paired story draws. A point miss makes the
test negative. An interval miss alone is inconclusive. The claim
is restricted to a common starting checkpoint and these open
panels. Even a positive result cannot establish that the summaries
represent causal order, transfer to new stories, or save bytes.

## Setup and audit

Match F359 student and F371 Split forecasts. Reproduce F354
validation and rates at the schedule endpoints. Verify the
clean and altered inputs, teacher state and clipping logic.
Check Child against F354's original objective, both heads'
independent gradients and the weighted mean. Perturb another
piece and require the first message unchanged. Check the first
nonzero EMA step and teacher isolation. Check every stored
trial's IDs, reconstruct path decisions and intervals again
on CPU, verify the log lengths and replay the evaluation from
each checkpoint. Stop on failed setup or nonfinite results.
Allow 120 minutes per stage on GPU 0 subject to the remaining
campaign clock. Keep the exam closed.
