# F543 · Can retrieval help without announcing the question?

[F534](../00534-recsa-words/README.md) and
[F541](../00541-recsa-floor/README.md) gave the locator the right
time to predict a specific repeated word. Test it on every next ID
of a continuous passage, including punctuation, words outside the
candidate vocabulary and stories with no matching word at all.
Keep both models frozen.

## Three views of each story

Use only open TinyStories shards 46–48, the F257 tokenizer and
F257 training text for filler. In a model-free support count
1,436 of 15,000 stories met the length and punctuation tests,
with about 1.86 potential repeat opportunities per 128 positions.
Select without regard to repetitions, answers, names, parts of
speech, successes or model predictions. Require 225–512 subwords
and a sentence end that leaves at least 64 IDs before the cut
and 160 after it. Use the last such end.

Choose 2,176 distinct documents, disjoint from F534. Use
per-shard permutations and balanced cycling with seed 5431.
Reject duplicate canonical stories, duplicate final 128-ID
sequences and those matching F257 training exactly. Reserve
128 documents for checks and report the remaining 2,048.
Use a different F257 filler window of 16,385 IDs for each
document. Use 1,088 windows starting at 276M and the rest
starting at 351M, outside the actual F441, F520, F522 and F534
locator regions. Require a separation check before admission.

Put the 128 targets at 16,257 through 16,384. Questions are at
16,256 through 16,383. Use true preceding IDs after each prediction.
A whole history has 16,385 IDs, the last never a reader input.
Lay the original story over the end of its filler window, with
the same paragraph marker as F534 immediately before the story.

* **Intact.** Keep the complete story at the end.
* **Interrupted.** Keep the suffix in place. Move the prefix and
  preceding marker earlier by 3,072, 7,168, 11,264 or 15,360
  positions. Balance lengths on each panel. Fill the gap with
  the original filler from those positions.
* **Removed.** Keep the suffix and restore the original filler
  before it. This removes the intended source, leaving chance
  matches elsewhere possible.

All three versions share each last-32 query. Intact and Removed
share the distant bank as well. These placements allow exact reuse
of searches. Never transfer an answer or reader activation across
histories. The interruption is artificial and the intact text is
natural. Document length and available boundaries select the sample.

## What can search and the reader see?

At the start of the last block, freeze an index of the first
15,744 visible IDs. Index every eligible occurrence whose center
and both 24-ID sides are in that bank. Use F534's same 192 candidate
IDs, whole-word check and masking, and its final Hard locator.
Each query uses only the 32 visible IDs ending at the question.
No word list, query ID, placement or score tells the model whether
a repeated target is coming. The fixed candidate dictionary
remains a prior. Compare these methods on identical banks.

* Scan every normalized 128-dimensional key by dot product.
* Tree uses [F444](../00444-recsa-index/README.md)'s balanced
  binary content partition, scoring only children of the live
  width-eight beam. Do not rescore or fall back to Scan.

Keep scores in float64 after locator embedding, break scan ties by
bank order and tree ties by node order. Record actual comparisons,
build size and coverage. Charge methods separately including
duplicate banks across conditions. Exclude tree construction,
encoder, reader and vocabulary work from comparison counts.
No wall time or whole-system complexity claim.

Use F534's Age4 baseline and open each first choice at virtual ages
128–121 for just the current query, in all layers. Compute both raw
forecasts and F541 Floor at .05 bits. Use the same true history
at every step. The temporary intervention never changes stored
states for later questions. An efficient replay may reuse prior
causal keys and values but must compute the modified query's own
projection, including its self key and value, in each later layer.

## Qualification

Verify the input code, configurations, weights and archived
forecasts of F534 and F541. Stop on mismatches, exposed answers,
nonfinite values, unsafe probability bounds, failed score
accounting or insufficient support. Require at least 2,000
eligible repeat events on at least 800 reporting documents.
An event is a whole-word candidate target with a matching
whole-word center in the original prefix, all 24 following key
positions before the cut. Count the final ID as word-final.
A correct group is the aligned group of any such source.
Annotations are for evaluation only.

On the pilot find the earliest such event per eligible story
and use the first 64 distinct stories. Confirm the actual
interrupted reader can save at least .10 bits on average with
a supplied matching center versus both Age4 and the center
displaced by XOR 64, using the latest matching center. Require
the source to be searchable. Reproduce archived F534 examples.
Compare every one of the 128 positions in all three layouts
against literal separate reader interventions for one full pilot
triplet. Check Age4, Tree and Scan independently. Report any BF16
logit drift. Require maximum absolute logit error ≤.25, mean
absolute target cost error ≤.002 bits and at least 99.5% first
choice agreement in each method and placement. If there is
numerical drift label the efficient replay as such.

Change unseen suffixes and verify identical earlier outputs. Check
multiple times in the final block. Match tree choices and work to
the literal F444 search on pilot queries including full-width
agreement in the absence of ties. Check Floor against F541 on
10,000-way real examples and require ≤2e−11 bit excess and mass
error throughout. Save all source offsets, IDs, choices, work,
logit fingerprints, per-position costs and first choices,
plus full example forecasts. Repeat in a fresh process and audit
on CPU. Never consult closed data.

## Decisions and diagnostics

Score all 262,144 natural next IDs per placement using the full
10,000-way distribution. Report savings over Age4 in bits per ID,
first choices, harm and cost. Primary is Tree with Floor. Bootstrap
5,000 draws of whole reporting stories, seed 5432, retaining the
three placements and method pairing, with percentile 95% bounds.

* **Deployment.** Require ≥.001 bits per ID saved on Interrupted
  with positive lower bound, and mean extra cost on Intact and
  Removed ≤.001 each, including their upper bounds.
* **Evidence.** Require a Tree saving on Interrupted exceeding
  its Removed saving by ≥.0005 bits per ID with positive lower
  bound. Also require ≥.05 bits saved per repeat event on
  Interrupted. This tests the intended source's contribution.
* **Budget.** Require at most 20% of exhaustive comparisons on
  every placement. If protected Scan saves ≥.001 bits per ID
  on Interrupted, require Tree to retain at least 65% of its
  mean saving and have positive lower bound above 50% of that
  saving. If Scan misses the utility floor the retention test
  is inconclusive unless the work limit fails.

Point misses are negative and uncertainty alone inconclusive.
Also report raw Tree and Scan, correct earlier groups for repeats,
costs on non-repeat positions and diagnostics on familiar versus
held-out locator words. Do not pool placements or promote secondary
slices. No model fitting, generation or claim about unknown text
distributions or long-run feedback.
