# F299 · Does raw adjacency alone teach category neighborhoods?

[F290](../00290-subword-neighbors/README.md) found that a key trained
to match a story with its continuation recognized related animal
words across different stories. But [F281](../00281-subword-matched/README.md)
selected eligible stories and constructed training batches with
synopsis and name metadata. Can we get the same kind of result
directly from the token stream?

## Remove all metadata from training

Use only [F257 train](../00257-subword-corpus/README.md) and the
[F263 Mean](../00263-subword-recursion/README.md) checkpoint.
Draw offsets uniformly with NumPy seed 2991, without replacement,
in groups of 256. Use the first 1,024 groups in which no two
rows have an identical 16-ID continuation or 64-ID prefix.
Take 262,144 rows from a single predetermined permutation sample
of 1,280 groups. Check unused groups suffice. No filtering by word,
document, synopsis, subject or ending. Some positives can cross a
story boundary. Save the exact offsets. Exclude the open report,
validation and any labels from training. The closed exam stays sealed.

* **Adjacent**, primary, contrasts each group of 64-ID passages
  against the immediately following 16-ID fragments in both
  directions. Pair it with all 255 other rows as negatives.
* **Rotate** rolls the 16-ID rows by one within every group.
  No correct partner remains. The inputs and optimizer match.
* **Protected** uses the Adjacent objective plus F289 Both.
  Recover the input IDs both from the original F263 writer
  and from the live writer on 32 active pairs per update, each row
  once across training. Each of the four text losses has weight
  one. Exclude all protected losses from the projection.

Use the F284 model, initialization, rates, 32-row encoding batches,
gradient clips and 8,192-update schedule. The 3090 is the target card.
Use the same eight orders for all arms. Keep only terminal weights.
Report validation old and new readback at the original F284 checks.
F290 and F284 on the 4090 remain descriptive references. We changed
the stories, batching and filtering together. Avoid causal claims
about any one of those factors.

## Decision

Repeat F290 on the same intact, neutral, fixed, name-swapped,
scrambled and pooled 16-ID cases from 336 stories. Use the same
separately written F263 packets for joint address and detail.
Require the F290 family gates on Adjacent with Rotate replacing
Shift. Four-way accuracy at least 40%, 95% lower bound above 25%,
both directions, both orientations and pooled top-five precision
above 25%, summed variance at least 0.001, largest packet share at
most 5%. Positive paired lower bounds over Rotate, F263 Mean,
character trigrams and the neutral intervention. Use F290's 5,000
whole-episode draws stratified by orientation. Conditional on four
familiar pairs only. Report the same gates for Protected.

Also measure F278 matched synopsis retrieval, random four-way
retrieval, direct root fidelity for original and new text packets and
the donor control on 2,048 F263 report rows. A stronger combined
finding requires a passing protected family score, at least 95%
old and current token recovery, a 30-point donor lead for both
and a paired lower bound above −5 points against Adjacent on the
animal task. Report matched synopsis scores separately, with 60%
the F283 target for a useful synopsis key. No parameter choice
from these probes.

## Verification

Bind all upstream artifacts. Check the 3090 F263 replay against
archived F263, measured by agreement of at least 99% of token
choices, and require bitwise same-card replay. Repeat F290's
primary family choice from saved key bytes. Check absolute source
adjacency, group uniqueness, null rotation, known controls,
old-reader isolation and the optimizer on disposable copies.
Save training schedules, weights, packet bytes and decisions.
Regenerate terminal diagnostics and all outputs, and independently
recompute inputs, choices, intervals, retention and the decision
on CPU. Stop on any failed dependency, nonfinite result,
replay mismatch or command over 125 minutes.
