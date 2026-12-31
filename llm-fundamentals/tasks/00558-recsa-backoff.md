# F570 · Is the continuation gain more than adapting to the vocabulary?

[F569](../00569-recsa-echo/README.md) found 1.91 bits per ID
from remembering the successors of matching phrases in the plays.
But its neural reader, trained on TinyStories, spent nearly ten
bits per ID on this unfamiliar text. Single letter pieces, speaker
labels and frequent words could explain much of the improvement.
Compare increasingly informative controls on the same unedited
streams. Keep the model frozen. Never use the closed exam.

## Change only what the next layer can remember

Use every consecutive F569 reporting ID, the same prior 16,384
successors, and only prior text at prediction time. Insert a new
ID after scoring it and drop the oldest. The one-ID predecessor
of the oldest record can fall one step outside the window.
At each of the first two stages mix a new empirical distribution
into the output of the preceding predictor. Use exactly F569's
Bayesian grid and priors, one independent posterior per stage,
no future labels and no posterior resets. Skip an empty match.

1. **Base** is F567 Local512.
2. **Frequency** adds the historical marginal frequencies of
   all 10,000 IDs with the same weight on every earlier observation.
3. **Previous** adds the historical continuation distribution
   conditioned on only the immediately preceding ID. Consider
   every matching position. No cap.
4. **Phrases** adds the F569 Long continuation forecast conditioned
   on the current 2–16 ID suffix, using the same 16-candidate
   cap and the same four separate posterior bands. Compare with
   **Broken**, replacing only this final evidence by F569's
   displaced label control. Also retain F569 Long alone.

As a diagnostic, remove the neural reader entirely. Use the
smoothed marginal (count + .01)/(16,384 + 100) and then the
one-ID conditional smoothed toward that marginal by adding
one prior observation per distinct observed successor in that
context. Back off to the marginal if unseen. Call this **Counts**.
Apply the adaptive phrase layer on top (**CountsPlus**). An
additional simple full-path Bayesian mixture of CountsPlus and
Phrases with equal prior tests whether one can adapt to which
predictor works without a domain label. This costs at most one
bit extra over a complete stream versus either one.

## Label use and criteria

For evaluation only, separate IDs on lines ending with a colon
in the original plays, assigned by the final byte's line. Among
the remaining tokens (all tokens in TinyStories), separate those
containing no ASCII letter, those with letters, and the subset
whose piece consists of a whole alphabetic word of at least
three letters preceded by an optional space, bounded by
non-letters in the original bytes. This last metric excludes
fragments and many repeated labels. It does not exclude every
proper name. Report share and total gains for each category
relative to the same Base and Previous forecasts. The contexts
still include everything. No filtering for learning or lookup.

Primary criterion on each stream is an additional gain for
Phrases over Previous of .001 bits per ID on TinyStories and
.05 on the plays, and the same improvements over Broken.
Test the same cutoffs separately for whole-word IDs without
speaker labels as a secondary. Each gain requires positive lower
95% endpoint. Point misses are negative and interval-only misses
inconclusive. Report Counts and the mixture separately. Use the
same 5,000 circular block draws over 64 consecutive windows as
F569. Divide each draw's summed gain by its corresponding number
of included tokens. Carry-over limits interpretation as in F569.

Recheck F567 and F569 hashes and scores, timing, normalized
conditional counts, a planted continuation control, pre-update
odds, full distribution bounds, no future influence, token line
and word annotation, interval and decision fixtures. A new
process repeats everything. An independent CPU audit recomputes
all historical counts, mixtures, labels and decisions. Do not
claim that a lower loss demonstrates understanding the plays.
