# F326 · Can two phrases share a learned symbol?

[F306](../00306-subword-symbols/README.md) and [F312](../00312-subword-widerate/README.md)
found useful distances between symbols. Matching identical IDs gave
14.99% on eight-way choices against chance of 12.50%. Product codes
make literal reuse difficult because each field has 4,096 choices.
Test a single shared vocabulary where any active ID can match any
other occurrence. This tests a separately stored search address.
Keep reconstruction fixed by using the original saved text outputs
of [F310 Both](../00310-subword-breadth/README.md). No changes to any
Transformer, no training on the open panel and no closed exam.

## Learn with continuous text

Bind [F299](../00299-subword-adjacent/README.md)'s original 262,144
training offsets, grouped in 1,024 batches of 256 on F257. Use its
eight seeded orders of batches (NumPy seed 2831). Each input is just
a list of 64 IDs or the 16 that follow them. Include repeats. No
ordering, word list, category, marker position or document metadata
enters the model. **Adjacent** matches each 64-ID passage with its
16-ID continuation. **Rotated** instead matches each with the previous
row's continuation in the batch, wrapping around and displacing all
partners. Fixed positives and negatives recur over eight passes.
**Initial** uses the same untrained parameters.

Use one CPU model for both sides. Average a learned 128-vector per
subword with [F315](../00315-subword-countwords/README.md)'s IDF
weights fitted on training fields alone. Linearly project to 512
scores without a bias. Center each row on its own mean, scale to unit
RMS and activate its 16 largest coordinates, lower ID first on ties.
Both arms initialize from one PyTorch seed 3261. Draw the input
table from N(0,0.1²), then the projection from N(0,1/128) in
variance notation. A score of two means the two 16-element sets have
two identical IDs, whatever their ranks. Save exactly 18 bytes of
9-bit IDs per passage for this read, sorted to remove rank. No
dictionary geometry after writing.

Train on the exact intersection scores, using the mean of cross-entropies
in both directions over the 256 candidates. Use a straight-through
surrogate for the hard gates. The backward derivative is that of a
sigmoid at temperature 0.4 with the detached midpoint of ranks 16
and 17 as threshold. Add 0.1 times mean squared deviation from
one of per-symbol batch usage divided by 16/512, combining both
sides. This pressure discourages universally active symbols.
AdamW with PyTorch default moments and epsilon, weight decay 0.01,
global gradient clip 1 and cosine decay of the rate from 0.003 to
0.0003 inclusive over 8,192 steps. No tuning by panel performance.

Score the initial state and steps 256, 1,024, 2,048, 4,096, 8,192 on
1,024 64-to-16 validation pairs at stride 96, grouped by 256.
Keep both orders, positive and negative overlap, usage, loss and
retrieval. Save each step's scores before the update. Use terminal
weights for the comparisons. Stop for nonfinite values, corrupted
data or exceeded budgets. An interruption, mismatch or failed replay
is inconclusive. A collapsed vocabulary is a finding, so keep the
same full schedule even if usage drops. Cap each fit at 2,700 seconds,
all commands at 6,000 seconds each and the ledger at 170 minutes.

## Does overlap carry information across different words?

Use the previously inspected [F313](../00313-subword-filtered/README.md)
panel. Its 768 excerpts lack exact training matches. Individual
words may be familiar. Apply the same 48 galleries, both directions,
eight choices, fractional top ties within 1e−9, and 5,000 paired
gallery bootstrap draws by orientation (seed 3101) as F310.
Average within each gallery first. Evaluate all 768 queries.

* Keep the F310 intact, neutral, moved and fixed-context probes.
  In the neutral view “thing” replaces each marker. The latter
  two constructions can be ungrammatical.
* For a stricter diagnostic remove every subword present on both
  sides of a gallery from all 16 passages in it. Remove by ID
  before encoding. Require at least five IDs and the marker left
  in each passage. This is deliberately informed by the candidate
  sets. It tests sharing beyond literal token overlap. It changes
  length, style and content and cannot qualify a deployable index.
* Record hits with no shared symbol, ties, true versus distractor
  intersections, symbol usage and complete address collisions.
  On the intact panel also evaluate correct choice with all 16
  tokens of the destination read back exactly from Both. Charge
  its additional 1,024 bytes separately from the 18-byte key.
* Compare identical paths with Initial and Rotated. Compare the
  preselection continuous scores by cosine and a same-width
  read with 8 or 32 winners (9 or 36 bytes, no retraining).
  These diagnostics cannot substitute for 16 winners in the decision.
  Recount raw subword set overlap. Include F310 character trigrams
  and Adjacent, F315 counts, F312 Synopsis Count48 and Fit48. Those
  studies differ in objective, capacity, metadata and stored bytes.
  Any effectiveness comparison against them is descriptive.

**Single-symbol transfer.** This separate label-informed diagnostic
uses each of the six pairs of word indices out of four in each group
as support. Learn one symbol per group by maximum excess prevalence
inside that group over the remaining support, breaking ties by lower
symbol ID. Predict among eight categories on the other two words
per group by checking symbol presence, with split ties. Use only
intact support. Score intact and neutral queries with the same
selection. Average over the three test appearances of each row.
Compare with Initial and Rotated. These are post-hoc labels from the
same 32 words. No independent concept claim or confidence bounds
from this cross-validation.

## Qualification and decision

Require F257, F299, F310, F312, F313 and F315 source and score hashes,
the exact F299 stream and orders, zero F313 training matches,
all controlled edits, and the saved F310 and F315 references. Check
F310 Both returns at least 90% of destinations exactly. Check both
marker positions, all eight categories and 32 words on the actual
inputs. A privileged marker-only oracle must get 100% when packed
and read through the same literal interface, zero when displacing
the correct words, and 12.5% when neutral. Exercise high and low
bits, malformed packets, overlap controls, support splits, hard
scores and optimizer movement. Require an actual toy learner to
separate eight distinct associations using the same hard gates.
Requalify after any change of configuration. Block on a failed setup.

Primary signal requires Adjacent intact's 95% lower bound over
12.50%, positive paired lower bounds over its neutral panel, Initial,
Rotated and character trigrams, a lower bound over chance after
removing shared IDs, both directions and at least six groups above
chance on intact phrases. Require no packet above 5% of the panel,
and at least 128 of 512 active symbols overall. These breadth and
collapse checks follow F310 and require use of at least one quarter
of the vocabulary.

Call the small vocabulary competitive only with this signal, an
intact point score at least 25% (the F310 criterion), a positive
paired lower bound over F312 Count48, lower bound above −5 percentage
points against the F315 count table, and correct choice with exact
return above 20% and significantly better than uniform. Those last
three margins follow F315 and F310. All criteria together give
success. A completed miss is negative for the joint test. Report
evidence of a narrower signal even on a miss, and distinguish a
missed margin from evidence of inferiority.

Replay all held-out choices from serialized weights in a fresh process.
Independently parse packets and reconstruct scores from the saved
word table and projection. Recount the gates, controls, training draws,
scores, intervals and transfer on CPU. One initialization. Positive
results merit a fresh word set. A distributed intersection need not
behave like one symbol with a stable referent.
