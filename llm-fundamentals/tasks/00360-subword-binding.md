# F372 · Can child messages learn an address for who did what?

[F368](../00368-subword-attachments/README.md) obtained 81.25% by
assigning one frozen local key to each known actor. Can a readout
trained on artificial symbol matches recover the advantage without
looking up the name in either passage?

## Freeze content, learn the match

Keep the F332 Paired encoder, decoder, merge and key readout frozen.
Use two 8-ID children per passage. Each is an opaque stored 512-value
message. For content merge two copies of the same message and use
the resulting ordinary 128-value Paired key. Reproduce the F368
duplicate-child keys and centered LocalKey result as a setup check.

For matching fit a shared network from a child message to 32 normalized
numbers. Standardize inputs using training-only coordinate means and
deviations, then use a 128-unit hidden layer with GELU. Make 65,536
8-ID inputs, in pairs. In each batch generate different first IDs
without replacement and independently fill the other seven positions
of both sides uniformly with replacement, excluding that batch's
first IDs. Randomly shuffle the partner side. Use F257 IDs 4 through
9,999 excluding **every ID of all evaluation texts**. Reserve 256 more
IDs entirely from fitting for use as unseen first symbols in a pilot.
This exclusion applies to the new head. The frozen model already
knows its vocabulary.

Use 256 batches of 120 pairs, four passes and 1,024 CPU updates per
trained head. Hold out 32 batches of 64 pairs for the diagnostic pilot
and measure 64-way matching there, with no tuning. Use one
initialization and a fixed data seed. Give the heads only the
messages and matching row indices. Minimize symmetric in-batch
cross-entropy on cosine similarities divided by 0.07. Use AdamW with
weight decay 0.01 and cosine learning rate from 0.0015 to 0.00015.
Compare Matched against Initial (no updates) and Displaced, otherwise
identical with all positive rows shifted one position on a shuffled
side. Also check direct cosine of the raw message.

Training specifies **what position stays constant**. Copying the
first symbol is a valid shortcut here. This is a test of learning an
alignment rule from synthetic data, with no supervision about English
meanings. It cannot establish discovery of names or grammatical roles.

## Test and diagnosis

* Original uses all F368 passages, with Tim/Sam and Ben/Tom. Fresh
  uses the same 64 descriptions with Jack/Bob, Jim/Dan, Bill/Joe,
  Alex/John, Henry/Adam, Matt/Harry, Paul/Ray and Fred/Leo. Keep
  both directions, both actor assignments, both orders of each side
  and both topics in each alternative. The two candidates differ only
  in which actor fills each role. This gives 512 and 2,048 decisions.
  These are repeated open templates. The new names test transfer to
  different IDs on the same content.
* Shift is a separate positional stress check on all Fresh trials.
  Move each period to the start of its child, preserving the bag but
  shifting the name to second position. These are boundary fragments.
  Shift and pilot are diagnostic only.
* Independently shuffle the two child packets per record. For each
  query and candidate, match the two addresses by maximizing summed
  cosine over both assignments. Rank candidates by cosine between
  concatenated content keys with that alignment, without centering
  or including the match score. No tokens, role indices, markers or
  ordering labels enter this lookup. Repeat without shuffling and
  require identical choices. Average the two content scores for a
  matching tie. Credit ties within 1e-9 halfway throughout.
* Compare supplied actor alignment with the **same** content scoring,
  and equality of first ID read directly from decoded child text.
  Count agreement and permit skipping duplicate scoring when identical.
  This measures the attainable performance under perfect alignment
  separately from learning to align. Report actor matches over both
  candidate comparisons and decision scores by word and topic order.

## Decision and checks

Require on **each of Original and Fresh** Matched at least 90% actor
alignment accuracy, 75% correct choices overall, 70% in each topic
order and ten percentage points over both Initial and Displaced in
overall choices. A point miss is negative. Treat success as restricted
to this fixed artificial setting, with no independent-trial inference.

Check the F368 source hashes, name substitutions, unambiguous actor
IDs, balanced alternatives, exact held-out exclusions and known
synthetic identity, inversion, ties and broken position controls.
Read back all evaluation children including Shift. Test thresholds,
score invariance and replay. Stop inconclusive for failed prerequisites,
nonfinite values or replay mismatches. Independently recount on CPU.
Use GPU0 (3090) with a 10% cap for brief frozen inference, up to eight
CPU threads or workers and 12 GB host memory. Limit commands to 3,600
seconds and the study to 100 minutes. Keep closed data sealed.
