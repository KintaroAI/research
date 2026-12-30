# F331 · Do the learned symbols transfer to different words and neighborhoods?

**Open evaluation only.** [F326](../00326-subword-lexicon/README.md)'s
literal 18-byte set worked on 32 words from eight familiar categories.
[F312](../00312-subword-widerate/README.md)'s best 48-byte dictionary
address depended on similarity between different IDs. Check both
on [F328](../00328-subword-fresh/README.md)'s 32 different words
and eight new categories. Use those results for word counts, neutral
edits and chance. No training and no closed exam. Reuse all thresholds
from F326 for the primary literal comparison that still apply to this
panel, and keep the new neighborhood test separate. This gallery is
open and available to us. Every model and dictionary predates it.

## Frozen measures

* Reproduce F326's Initial, Adjacent and Rotated top 16 of 512, using
  9 bits per symbol. Pack each 16-ID excerpt independently, then score
  its sorted bytes by set intersection alone after physical readback.
  Include cosine of all 512 scores before discretization as a diagnostic.
* Reproduce F312 Synopsis with its frozen F286 4,096-entry dictionaries,
  32 fields of 12 bits each. Score reconstructed vectors by cosine and
  independently count identical IDs in corresponding fields. Include
  the original centered full vectors. Neither the literal nor vector
  comparison gets labels, a marker position or an offset field.
* For each score repeat with “thing” in place of the noun. Keep only
  opposite positions. In each local gallery compare eight choices.
  Pool across all galleries and remove all examples of the exact same
  word. Give tied items fractional credit including at the top-ten
  cutoff. Report 5,000 paired intervals for the local task, sampling
  whole galleries within orientation. Report pooled precision, groups
  and examples descriptively. Use the exact F328 definition.
* To test concentration, also aggregate over 12 independent contexts
  for each word at one position. Average binary presences for sets or
  unit vectors for Fit. Rank all 31 different words in the opposite
  position by cosine. Report the fraction related in the top three
  (chance 3/31). Repeat with the neutral texts. This diagnostic uses
  word identities for averaging. It is a probe of how the representations
  are organized. It cannot be used for blind search.

## Decision

For literal Adjacent require at least 25% in the local task and positive
lower paired 95% bounds over chance, neutral Adjacent, Initial, Rotated
and F328 trigrams, plus a lower bound above −5 points versus F328 counts.
Require at least six of eight groups above chance locally and in the
pooled top ten. Require pooled precision above chance, neutral and Rotated
and within five points of counts or better. Require at least 128 symbols
used and no identical packet for over 5% of the intact panel.
A missed point threshold is negative. An interval miss alone is inconclusive.
Report all other methods and pooled groups as diagnostics. A single failed
method is no evidence against all discrete representations.

Before the new reads recover the 768 old intact packets byte-for-byte
for Adjacent, Rotated, Initial and Fit. Require all source hashes, both
F328 count traces and directional choice layouts, chance and oracle
checks, and round trips on packed symbols. Test matching fields, shifted
word labels, word averaging and ties including the pooled cutoff.
Use F310's 3090 GPU for vector keys and F326's CPU settings for literal
signatures. Require matching replay, an independent CPU recount from
serialized messages and no change to frozen artifacts. Stop on any
inconsistency or a stage exceeding 20 minutes.
