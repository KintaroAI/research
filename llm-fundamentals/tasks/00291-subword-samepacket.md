# F303 · Can a nearby summary open its own story?

[F290](../00290-subword-neighbors/README.md) found dog near puppy using
one model for search and a separate F263 packet for text. Does a **single
saved root** support both operations? Use the same open 336 snippets and
fixed 42 galleries. Freeze all models. No training, new documents, fitted
scores, tuning, or closed exam.

## One source per address

Compare [F289](../00289-subword-preserve/README.md) Both and Current,
[F284](../00284-subword-adapt/README.md) Next and Synopsis, and
[F263 Mean](../00263-subword-recursion/README.md). Each writer packs
16 original IDs into one 1,024-byte FP16 root. Discard the working
text and children. From the same bytes, independently

1. rank the four opposite-side candidates by centered cosine of the
   root or its frozen projection (Mean has only the root), and
2. use that writer's own reader to unpack 16 greedy IDs, without
   a query, key, labels, supplied children or preceding answers.

Project on demand. Caching both root and projected key would cost
2,048 bytes. Comparison against F290's separate F263 detail is
diagnostic only. Even a perfect 16-ID read costs far more space
than a direct 28-byte copy at 14 bits per ID.

Use F290's 16-ID validation means for both sides, computed separately
for each representation. Use FP64 cosine and split votes among all
scores within 1e−9 of the maximum. All four families occur once on
each side. Each query has one related destination with a different
word in the opposite half. Use the same natural and edited rows,
in order. Class labels and marker positions enter scoring only.

## Did the right words come back?

Let w be the fraction of a query's vote on its correct destination.
Count the following separately over **all** queries in both directions.

- **Address** is mean w. **Readable return** multiplies each w by
  exact recovery of that destination's 16 IDs before averaging.
  **Marker return** instead requires its original animal ID at its
  original position. Also require the query to open correctly for
  each two-ended version. Report direct token, whole, animal and
  other-15-ID recovery on all snippets. A correct animal ID alone
  need not make a coherent phrase.
- **Uniform** uses w = 1/4 with those very same reads. **Swapped**
  keeps every address vote but delivers each of the three other
  candidate roots in turn, with equal weight. Credit is still
  against the intended original. A wrong address never becomes a
  correct return just because the reader invents the expected animal.
  Count that false appearance separately.
- Compare exact readability and marker presence of **all chosen**
  destinations, including wrong ones, to uniform selection over the
  same four. Measure excess selection of easy reads and report the
  fraction with both sides exact. Show precision among those pairs,
  or no estimate when none qualify. Never use that selected subset
  for the primary score.

Repeat ranking after re-encoding the first greedy reads as ordinary
16-ID inputs, on queries only, candidates only and both. Use the same
writer, projection and original center. Report changed vote mass
(one minus the sum of minimum vote weights), paired changes in address,
readable returns and selection bias, and packet diversity. Keep
first-pass text fixed for scoring. Opening every candidate before
ranking costs extra work. It is a diagnostic of lost information.

## Controls and decision

Use F290's address controls with the same keys. Replace both animals
with “pet”, shuffle surrounding IDs, compare identical forms, and
vary just the candidate animal within each fixed candidate context.
Keep the three matched, rotated and constant name edits. Show the
isolated marker embedding and supplied-marker frequency controls,
which receive extra information. Report intact scores by direction,
orientation and family, the stricter first 20 galleries, and pooled
top-five precision using F290's complete eligible galleries. The pool
shares destinations across queries. Apply its threshold without
claiming independent query-level evidence.
Save actual nearest texts and readings including errors. Physical
tie order is for display only.

**Primary is F289 Both's projection on intact text.** Reuse F290's
address screen. Require at least 40% correct, a 95% lower bound above
25%, both directions and orientations above 25%, pooled precision at
five above 25%, and positive paired lower bounds versus the neutral
edit, Mean, F290 Shift and character trigrams. Require variance at
least 0.001 and most frequent packet share at most 5% for both
its root and key. **Also require at least 30% readable returns**
and positive paired lower bounds over uniform and swapped detail.
Three in ten is above even a perfectly readable random address.
Report each gate separately. A control or re-encoded view cannot
rescue a failed primary. Compare Both with Current, Synopsis, Next
and its own raw root. Claim a gain only on its own positive paired
lower bound.

Use 5,000 paired whole-gallery resamples stratified by orientation
with F290 seed 2901 and percentile bounds. These are exploratory
comparisons conditional on four familiar word pairs and reused
stories. Even a positive result could reflect the marker words
alone. It cannot establish general semantic neighborhoods or a
self-organized vocabulary.

## Verification

On the 4090 bind F257, F263, F284, F289 and F290 verified inputs.
Check exact panel, edits, orientations and marker positions. Replay
the adapted validation roots, projections and decoded IDs. Require
the prior F290 Mean and F284 natural roots, keys where present,
and address results. Check known, tied, reversed, swapped and
unreadable examples, physical source erasure and donor delivery.
Preserve F290 batching. A weak reader or collapsed re-encoding is a
measurement. A lost source, drift in a known result, invalid or
nonfinite output, failed control, replay mismatch or command over
30 minutes stops the comparison. Save physical roots, transient
keys, reads, centers, scores, examples and digests. Verify in a
fresh process and independently recount on CPU.
