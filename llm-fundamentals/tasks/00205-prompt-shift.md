# F217 · Can a requested read recover a name written late?

**29 December 2026** · [F212](../00212-prompt-retry/README.md)
· [F195](../00195-tree-recall/README.md)
· [F189](../00189-search-transfer/README.md)

Local Ask in F212 won 97 and 99 medium pairs. The earlier spelling
was inside Local's fully visible first 256 bytes in 124 of 128
stories. Search had full access at the source on 126. Can four
requested reads still help once the earlier states were themselves
computed with limited access?

## Move both mentions together

Use all 128 medium (256–511 intervening bytes) and 128 far (640+)
cases in their original F195 order. Prepend exactly 6,144 bytes.
For story i, starting at zero, take the first 6,142 bytes of
**8,192-byte** report row 512+i from F146, then the corpus story
separator, two newlines. This is the first 6,144 bytes with its
last two bytes replaced. Keep the original 2,048-byte probe,
including right padding. Both mentions move by exactly 48 blocks
of 128. Their gap, offsets within blocks and offsets within search
tiles stay fixed. The four variants of each story and all readers
share the same prefix. Never select a prefix by its contents.

Count case-insensitive ASCII whole-word matches for each alternative
in that prefix, including repeated occurrences. Retain all stories.
The marked earlier spelling may cease to be the first literal match.
The report slice may start or end inside another story.
Report how many prefixes contain neither, one or both alternatives,
and split scores by any prior match and by shared first letter.
These are descriptive subgroups. Names, lengths and initials overlap.

## Fixed readers and request

Use both normalized F157 Dense checkpoints (1461 and 1462, FP32,
one RTX 4090). Dense attends throughout. Local reads the causal
current and preceding block. Search is the F189 Key reader with
32-byte tiles, four exact leaves and count-weighted summaries.
Run each cheap policy three ways through all four layers.

* Base uses the ordinary policy alone.
* Ask adds four full causal reads starting at the final query
  before the second spelling. The caller supplies the time only.
* Stale spends four reads 64 positions earlier. It needs advance
  notice. It matches the allocated rectangle and has fewer legal keys.

Use each layer's own available keys and values. Replace the selected
contexts before output projection so later layers inherit the changes.
The original mention is never reopened as a query. Keep the usual
computations even at replaced positions. Score every candidate byte
from the preceding logit, conditional on the preceding candidate
bytes. Charge four reads even for three-letter names. Use a batch
of two stories, eight padded sequences. Report routine and extra
legal scores, rectangles, beam scores, raw FP32 K/V bytes, timing
and peak allocation. One bounded request adds linear attention work
to the Local or Search pass. Reopening every position would cost
quadratic work. No streaming latency or speed claim.

## Decision

Require shifted Dense to win at least 32 of 128 medium cases and
have positive median influence on **each** start before continuing.
The new distractors and positions can weaken even Dense. This floor
is one quarter of the sample, just below F212's weaker long-gap
Dense result (33). It qualifies a measurable signal only. It does
not require preservation of the old Dense count. If either control
fails, stop as inconclusive and retain both Dense results.

Local Ask is primary. On **both** starts at medium distance require

* at least 80% of the shifted Dense paired count,
* positive median signed influence, and
* a strictly positive lower 95% paired bootstrap bound for the
  gain against Local Base and separately against Local Stale.

A valid miss on either start is negative. Apply the same rule to
Search as a separate secondary test. It cannot rescue a Local miss.
Report far results descriptively. Use the same 5,000 whole-story
resamples with NumPy seed 217 for all within-gap contrasts, including
Ask versus Dense and each shifted arm versus its F212 counterpart.
Report wins gained, lost and shared. Reuse saved F212 outcomes.

A win requires strict preference for the correct complete name in
both versions. Influence per story is the mean of the two log₂
odds in favor of the supplied name. Report mean and median, plus
the absolute mean negative log₂ probability per complete name for
the correct and alternative spellings. A shared initial cancels
from the likelihood ratio. Ranking two teacher-forced candidates
does not measure spontaneous recall. Shifting changes absolute
position, amount of history and competing content together. Even
a loss relative to F212 would not isolate damage to stored keys.

## Admission and verification

Check source, plan, checkpoint and archive hashes. Independently
reconstruct the shifted stream and name counts. Check all original
Dense paired outcomes against F195 and reproduce F212 scores on
the two pilots for every tested arm. Use the first same-initial
medium and first different-initial far story. On their shifted
variants check the F189 Search implementation, direct FP64 causal
sums at reopened positions, edits from each scored byte onward
and independent complete-name normalization. Check that the
first-layer keys and values at the earlier spelling agree with
Dense and that layer four actually differs under both cheap paths.
Check that Ask and Stale leave those earlier states unchanged.

Verify all shifted Dense scores independently at admission. For
each other shifted reader rerun the forward pass with independent
normalization and compare every stored score. Independently recount
the metrics, intervals, work and verdict from saved data. Stop on
failed admission, archive or audit mismatches, nonfinite values or
ten minutes per command. No training, new corpus or closed exam.
