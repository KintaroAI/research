# F647 · Certify close cosine winners before reading ownership

[F644](../00644-e5-canonical/README.md) stopped on two narrow margins
even though all 337 winner rows were right. Keep the separation flag
and rerun every input check. The one change is exact comparison for
flagged rows. The previous margin result and literal ID failures stand.
This test is about which vector reaches the frozen reader. Keep the
[F641](../00641-e5-vocab/README.md) downstream rules.

[F638](../00638-e5-lexical/README.md) used 81 tokens from the training
sentences. Hold its Full projection, records, questions and frozen
Qwen reader fixed. Remove the vocabulary hint. No training, no new
question templates, no closed exam. One RTX 3090, one hour.

## Conditions

Use [F636](../00636-e5-drift/README.md) Old and New transfers on Raw
and Byte codes. Also test unseen **combinations** on Raw. Names means
new names with the original verbs. Verbs means original names with
new verbs. All words were seen in one or both training periods. The
known event address and three fixed tokens of an eight-token sentence
are given to every arm. Five predicted slots hold two actors, action,
color and preposition.

* Soft feeds the five predictions directly to Qwen.
* Pool replaces each by the closest of 81 training tokens, shared
  across slots. Require exact replay of the corresponding F638 arm.
* Open allows every ordinary Qwen token in every slot, including byte
  fragments. Use the 151,643 base tokenizer IDs, excluding all special
  or added-only entries and unused embedding rows. Search the frozen
  **input** embedding table exhaustively with float64 cosine. Keep all
  151,643 IDs in scope. Represent each of 149,773 exact BF16 byte
  classes by its lowest ID. No distance-based grouping. Certify any
  decision within 1e−12 of another class. TF32 off. Record two leading choices, margins, ties,
  collisions and choices outside the training set.
* Swap copies both predicted actor slots from the Open sentence 192
  records away in a cycle of 384. Keep other slots unchanged. Report
  how many pairs this actually changed. Also use the fixed-order and
  unrelated address controls for each path.

Write and verify the predictions before scoring questions. Leave Qwen's
answer space unrestricted. An output tie fails. Keep each set of eight
questions as one panel. Count complete panels and their identities,
ownership answers, raw word recovery and collisions separately.

## Qualification and verification

Require original files and protected map to match, all four text and
damaged controls to pass F636, and unchanged Old/New Raw continuous
and pooled output tokens and top-two scores. Rebuild the class table from raw BF16 rows
and require exact agreement with the independent F641 file. Verify the
151,643 IDs, 56 shared classes and 1,926 affected rows. Reproduce the
original 81 known and 256 seeded unfamiliar probes, including all four
F641 failures. Require literal ID recovery on all known probes, byte
equality on every probe and the same vectors, logit hashes and gaps as F644. Report held-out literal ID recovery separately. Never infer
exact text from a recovered class.

Insert each probe at the end of the Qwen chat start. Require full
final-position logit equality between direct IDs and the class
embeddings for each request. Rotate winners by one within each group
and require different vectors and logits on every row. Include
synthetic exact aliases, close but different rows, angular ties and
invalid vectors. Stop on any missed prerequisite. Recompute the
complete cosine ranking for all 11,520 predicted slots in a second
layout by transposing the multiplication and normalizing raw float64
dots afterwards. Flag if either winner gap is at most 1e−12. Require the same
winner and both scores within 1e−12. Report runner-up differences
separately. Count these diagnostic comparisons outside deployment.

## Adjudicate close cosine comparisons

When flagged, revisit all distinct classes in float64 and keep every
candidate within 1e−10 of the best, including both leaders. The wider
band guards against layout-dependent rounding near the flag. For each
candidate k, compare (x·k)/‖k‖ for the same x. Convert the finite binary
coordinates of each vector to exactly scaled integers. Compare signs
first. For two positive dots compare the squared dots times the opposite
squared length, using arbitrary precision integer products. Reverse
that comparison for two negative dots. Treat an exact tie at the top
as a failed qualification. Require the FP64 winning representative to
agree with exact comparison on the candidate list. No identity shortcut,
trained-word hint, special treatment by ID or vocabulary deletion.
Additional sweeps and exact comparisons are charged separately.

Reproduce both flagged probes, including their original runner-up.
Require successful checks on >2 competitors, negative and zero signs,
exact aliases, near scores, invalid vectors, true ties and disagreements.
The certification covers the candidate band. This is not a formal
roundoff proof for all excluded scores. Fail on a changed probe or
an unresolved comparison before scoring any ownership questions.

## Primary rule

Open must meet the F638 conditions without narrowing the lexical search.
On New Raw require at least 70% individual answers, at least half
of the same text panels, 16 more panels than the original frozen reader
and positive lower 95% bounds versus that reader, fixed and unrelated
addresses, Soft and Swap. Retain at least 107 of 118 earlier Old Raw
panels on both Raw and Byte input, as well as 90% of the earlier 116
Byte successes on Byte. Compare within the same question panels,
20,000 draws of the 24 original actor-pair clusters, seed 641.

Judge composition separately. For **both** Names and Verbs require at
least 70% correct answers, at least half the panels that text solved
and a positive lower bound against fixed, unrelated and Swap. Report
every cell even on failure. These are crossed combinations of two
trained casts and two verb pairs. They do not test unfamiliar words,
writing without supplied addresses or a new language.
