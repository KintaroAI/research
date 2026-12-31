# F549 · Do paired gains travel to different stories?

[F546](../00546-recsa-sharedprice/README.md) improved average
prediction slightly while roughly halving reader time on one
open panel. [F544](../00544-recsa-pointer/README.md)'s token copy
head was much cheaper. It also helped but retained less of the
forecast gain. Repeat the **predictive** findings on a disjoint
panel. Measure live retrieval and elapsed time separately.

## Frozen deployment

Use [F542](../00542-recsa-calibration/README.md)'s two banks with
49,152 records each. They share distractors. Exactly one bank
includes the source for any question. Use the same arrival order,
12 streams of 128 questions from each of two shards. Both searches
return two candidates each. RareKeys uses lexical overlap then a
key score among the next 15 passages. Even uses a balanced content
tree and the best two scores among 192 visited leaves.

Store 128 subwords, skip 96, observe 96 and predict the next 32.
The resumption time is given and each forecast sees the preceding
true answers. Keep all models, thresholds and checkpoints frozen.
Compare the eight F546 readers, Recent, Three, Two, Quick, Shared,
Tail, Cosine and Pointer. Include its two offline interventions
Exchange and TailPrior. For Pointer include Count and Wrong as
in F544. Wrong rotates passage pairs by half a bank of questions
and recomputes both similarities against the correct question.
No availability labels, source addresses, outside answers or
future prices enter a reader. The same frozen
reader evaluates every trial. Reset mixture weights after each
32-subword continuation.

The F542 stories have been studied before with Two. They share
no canonical stories with the F478 development panel. Check this,
the F544 training and validation offsets and their exact windows,
and the original disjointness from F524 and F370. This is a test
of transfer to other documents at the same scale. Keep the
closed exam sealed.

## Qualification and controls

Match F546 references for all eight readers on 64 historical
trials including both banks. Also match earlier Count and Wrong.
Test future mutations, candidate exchange and probability accounting.
Recover F542 Two and prices under both searches and compare both
cosines to stored keys. Verify counts of actual hidden and vocabulary
rows. Require .02 bits per predicted subword saved by a supplied
passage in 256 pilots, with lower gain when shifted. Stop on any
failure. Reproduce deployment in a new process. Audit the ordered
evidence, priors, copy probability calculations, matched scores,
intervals and decisions independently on CPU.

## Decisions

Positive savings mean fewer bits per subword than Recent. Give
equal weight to present and missing trials. Count harms by whole
continuation and report size. Report first-subword, repeated-ID
and other-ID savings. Use 5,000 paired bootstrap draws of the
complete 128-question streams within shard, seed 5491. Keep both
banks, readers and selectors together. Report 95% intervals.

**RareKeys** is primary. Report decisions for the two readers
separately. Overall replication requires both readers to pass.
Classify a missed point as negative and an interval miss alone as
inconclusive. Apply the same criteria to Even separately as a
diagnostic. Its result cannot rescue a failure on RareKeys.

* **Shared** must retain 95% of both present and balanced gains
  over Recent achieved by Three. Require positive Three gains and
  positive lower bounds on the corresponding margins over 90%.
  Require a positive advantage over Exchange including its lower
  bound. Missing cost may exceed Three by at most .001 bits, with
  upper bound below .002. The fraction of missing trials harmed
  may increase by at most two percentage points. Report separately
  whether Shared also improved on Three including the lower bound.
* **Pointer** must retain 60% of Three's positive balanced savings,
  save at least .010 when present and beat both Count and Wrong by
  at least .003 balanced bits each. Require positive lower bounds
  against Recent, Count and Wrong. Require missing cost versus Recent
  at most .003 including the upper bound.

Show hidden and projected subword counts. Do not transfer elapsed
times to the new data without a fresh benchmark.
