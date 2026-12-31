# F601 · Is there enough information to answer?

The F600 greedy follow-up always had exactly one match. Can a
linear comparison of continuous summaries recover the correct
name when possible, recognize a missing or ambiguous link when
necessary and ignore conflicts unrelated to the query? Reuse
the F596 writer and Qwen embeddings. No new optimization or
generative calls. Only open probes. A single scoped follow-up
in the two-hour frozen reader study.

## Cases

Use six boxes, a size excluded from F600, with six distinct
objects, colors and names. Independent random assignment and
deranged listing order. Choose one query per panel. Make six
variants with both records always present and the same length.

1. Both facts present, unique answer.
2. Duplicate an unrelated object and an unrelated box color in
   the owner record. The queried path is still unique.
3. Replace the queried object by a seventh. No first match.
4. Repeat the queried object in another box. Two first matches.
5. Replace its color in B by a seventh color. No second match.
6. Give its box color to another B clause. Two second matches.

Pilot 32 panels per vocabulary. Main 256 panels per vocabulary,
seed 601 for familiar words and 1601 for replacements, offset
by 10,000 for pilot. All variants stay together. Neither the
query's position nor the kind of change is available to a method.

## Mechanisms

A query vector scans all six object clauses. Take the best
one and score only that clause against the six owner clauses.
Use the original F600 cosine sums. Compare the original first
slot convention with using a leading space for every word
consistently. The latter removes discrepancies between the
first color and its mention in another clause. Use continuous
slots throughout. Decode the winning second slot against the
same 32 names as F600. No discrete intermediate decisions
apart from choosing an index. Also compare a whole-sentence
mean of the spaced embeddings with cosine scores and its
own nearest-name readout. This removes the learned writer.

Compare forced greedy answers with a two-threshold rule at
each interface. Use one common threshold per step per method,
calibrated on the familiar pilot only. Count how many scores
reach it. Zero means missing, two or more means ambiguous,
one continues. For each step maximize the minimum fraction
of correct count categories on missing, unique and ambiguous
examples, then average accuracy, then choose the midpoint
of the longest contiguous tied range (earlier on ties).
Use threshold candidates from −1 to 2 by 0.01. Score the
second step for calibration where a unique first match exists,
using the actual greedy choice. No calibration on replacement
words or the main set. Report exact matching on selected words,
abstaining on a missing or ambiguous link, and the same exact
rule using the original facts as a diagnostic. An always
refuse control has 2/3 coarse accuracy.

## Checks and decision

First require perfect reference answers and refusal types on
all 384 pilot cases. Missing and ambiguous cases at both steps
must appear 32 times per vocabulary and each valid variant
must also appear 32 times. Require no positional shortcuts
on unique answers. Verify the actual 6+6 linear computation
against all 36 pairs on pilot only. Check score ties, missing
matches, unrelated conflicts and swaps, with real continuous
slot decoding on at least 95% of valid pilot examples in both
vocabularies. Freeze calibration and controls before testing.

For the original vector convention require 95% correct owners
on the two unique subsets separately, at most 5% false answers
on each invalid subset and 90% exact reasons for each kind of
failure. These criteria apply per vocabulary. Report each
baseline even if it wins, plus all six variants correct per
panel. Use paired panel bootstrap on complete panels with
5,000 draws, seed 6010. Claim a relative gain only if the
95% lower bound is positive. A failed point threshold rejects
that usage, an interval spanning zero leaves a difference
inconclusive. Verify by exact replay and independent recount.
Stop on failure of the input or measurement controls, nonfinite
values or deadline. A fixed grammar with supplied records
cannot establish general reasoning or retrieval cost.
