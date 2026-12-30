# F307 · Can a query follow a branch into a single root?

[F303](../00303-subword-samepacket/README.md) stored all four
candidate snippets separately. Can we merge them, discard all
children and still find the right one? Does a query need to
explore both sides or can the reader decide early?

## One mixed passage per set of alternatives

Keep the 42 galleries of [F290](../00290-subword-neighbors/README.md).
In each direction there are four 16-ID queries and four different
16-ID destinations. Each of four animal families has one member
on each side. Turn the four competing destinations into a 64-ID
passage. Repeat for every one of the 24 permutations. There are
2,016 passages, 8,064 queries counting order, 336 distinct
questions. These passages deliberately join independent stories.
There is no intervening text. The parent has seen all four answers.
This is a test of access **inside** that parent, conditional on
the correct set of four, with familiar words and open cases.

Compare [F289](../00289-subword-preserve/README.md) Both (primary)
with [F263](../00263-subword-recursion/README.md) Mean and
[F284](../00284-subword-adapt/README.md) Next. Keep their writers,
readers and any projection frozen. For all arms serialize only the
1,024-byte root. Erase all intermediate states and original text
before expanding. Generate two 32-ID messages from the root, two
16-ID messages per half and decode each child alone into predicted
text. Compute all outcomes for controlled intervention. The
following are simulated branch budgets, without timing claims.

* **Expanded**, primary. Rank all four predicted child packets
  directly by the 16-ID query. Use centered cosine on the same
  frozen projected keys as F303, or raw for Mean. Use F303's
  16-ID validation center for both query and candidate.
* **Greedy**. Rank the two predicted 32-ID nodes by the same
  procedure with a 32-ID candidate center from the two predicted
  halves of each F263 validation passage for that tree. Then
  choose the best child only inside the winning node. No reader
  was explicitly trained for 16-to-32 retrieval. Record separate
  first-hop accuracy and number of node scores, two plus two versus
  four. Greedy saves one of two second-level expansions.
* **Told half**. Use the correct half and compare its two
  predicted members. Also compare picking the best in a random
  half, averaging over both possible halves. This isolates the
  cost of committing to one branch. Four-way random access is 25%.
* **Retyped**. Read all four generated children as text then encode
  them as new 16-ID snippets before ranking again. Keep the same
  first decoded text for the fidelity measure. This uses more work.
* **Stored**. Keep and compare the four original separate F303
  packets, spending 4,096 bytes. Compare with F303's own text
  recovery. A 14-bit copy of these four snippets requires 112 bytes.
  The neural formats use more bytes than that copy.

## Score and verify

Repeat Expanded with neutral “pet” edits on both sides. Use the
same centers and orders. Never give positions or family IDs to
the ranking function. At each choice split ties within 1e−9.
Report correct address, correct address times exact 16-ID read,
and correct address times correct animal ID at its original
position over all queries. Include direct readback rates, uniform
selection with that same reader, per-position results, direction
and family scores. Give each gallery equal weight after averaging
its eight queries over all orders. Use 5,000 paired whole-gallery
draws stratified by orientation as in F290. No extra replication
credit for the orders.

Apply F303's primary thresholds to Both Expanded. Require at least
40% address accuracy with a 95% lower bound above 25% and above
chance in both directions. Require positive paired lower bounds
versus neutral and Mean. Require at least 30% joint exact return
and a positive paired lower bound versus uniform. Report losses
versus Stored separately. To favor Greedy require these same
thresholds on address and joint return (using its own neutral
and Mean comparisons), above-chance first hop by positive lower
bound, and paired lower limits above −5 points versus Expanded for
both address and joint return. Other comparisons are exploratory.

Check F303 report packet and search identities, rebuild every
query and order, prove exposure balance per position and half.
Check every physical root and its predicted intermediate nodes.
Use unaltered 32-row F303 microbatches, BF16 Flash and FP16
messages on the 4090. Compare explicit byte-only expansion and
decoding with the usual complete opening. Rerank from saved
bytes and recount with an independent CPU implementation.
Require synthetic ties, reversals, known and wrong first hops.
Stop for mismatched reference, failed controls, nonfinite values,
unreproducible scores or commands over 30 minutes.
The closed exam remains sealed.
