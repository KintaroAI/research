# F365 · Can projected parts retrieve a different piece of the same story?

[F361](../00361-subword-shortcut/README.md) found an excerpt's
parent 58.08% of the time in a 1,024-way search using means of
four projected 16-subword keys. The query there was literally
one of the four. Here the query shares **no positions** with
its stored passage. Can adding such a key to literal retrieval
improve the next 32 predictions enough to justify a second index?

## Fixed histories and access budget

Use the two 24,576-record [F360](../00360-subword-longrecall/README.md)
banks, starting with gap 96, then gap 0 as a diagnostic. Each has
768 active records and 23,808 distractors. Run all 1,536 questions
on both banks, one with the actual 64-ID passage and one without.
Keep the shuffled addresses, paired query order, protected 96-ID
suffix, 32 targets, frozen F258 reader and original Price and
Guard rule. No training or new material. These open cases have
been scored before. Keep the closed exam sealed.

Freeze the [F332 Paired](../00332-subword-align/README.md)
checkpoint used in [F353](../00353-subword-placement/README.md)
and F361. Apply it independently to each original 16-ID piece
and project each to 128 coordinates. Average the four record
keys, or six query keys, in FP64. The order within each piece
can affect its key. The order of whole pieces cannot affect
the mean. Store the pooled coordinates in FP16 before cosine
normalization. Keep the original text for all final reads.

* **Mean** uses the 128 coordinates, cosine similarity and the
  F360 Grouped balanced tree search. Use normalized bank vectors
  to partition. Each non-root node stores a normalized sum in
  FP16. Keep width 16 through 13 levels. Rank 48 leaves by
  cosine, preferring lower bank addresses on ties.
* **Sign** uses 384 sign bits per mean, with the common prefix
  of F325's seeded Gaussian projection (first 128 input rows).
  Use the same tree construction, branch scoring and leaf Hamming
  agreement as the old Grouped. F361 uses no validation centering.
  Keep that convention on both new paths. The old F325 keys have
  a different writer, centering and pooling, so this comparison
  matches the wire and search budget only.
* **Rare** reruns F360's literal subword and pair index unchanged.
* **Mean+Rare**, primary, alternates ranked lists, learned first,
  removing repeated addresses up to four places. **Sign+Rare**
  repeats this at F360's 48-byte leaf budget. Each runs both
  searches. Neither gets evidence from the diagnostic scans.
* Keep the old F360 Grouped and Mixed results from exactly these
  banks. Also compute top-four coverage by exhaustive leaf scores
  for old Grouped, Mean, Sign and the Paired direct 64-ID parent
  with the same six-piece query. This last comparison isolates
  the effect of projection before folding. Use scans for retrieval
  diagnosis only. Count the intersection, union, retained and
  displaced source hits with Rare.

**First** opens the leading choice. **Price** ranks the four
finalists by their summed negative log probability of 96 observed
IDs. **Guard** requires savings strictly greater than log₂ 24,576
bits over the prefix alone on the final 64 of these same IDs.
Reject to Suffix otherwise. Lock decisions before measuring the
32 new positions, feeding the preceding true tokens. Compare
with Suffix, Located and Full as in F360. Report coverage, source
hits, openings and actual prediction cost under both support
conditions. Time writing, index building, query, search, pricing,
refusal and actual conditional read in batched runs. Include
the old timings separately. Count per-leaf bytes, placements,
node storage, whole tree, working memory, writer parameters,
posting work, original text and reader calls separately.

## Qualification and decision

A successful self-match could follow entirely from exact reuse
of a piece. Recheck the first F361 bank of 1,024 stored passages
on the current GPU. Require cosine at least 0.999 on each
archived mean, direct key and projected query, and at least
99% agreement in top-one choices for original pooled keys across
4,096 excerpt queries. Report any cross-device differences.
Require the separate 256-story F360 pilot to reproduce its Full,
Located and Suffix costs at gaps 0 and 96 with at least 0.02 bits
of benefit for the supplied references. Reproduce a sample of
F360 Rare selections and costs. Check source and weight hashes,
pilot paths, full-width agreement, first-choice perturbations,
query isolation, price and refusal, and causal prediction.
Stop for any prerequisite failure, changed stored choices on
Rare replay, nonfinite costs or a stage exceeding 30 minutes.

Primary comparison is **Mean+Rare vs Rare at gap 96**, both with
four finalists. F360's alternative Mix gained 0.00027 bits over
Rare with an interval containing zero. Require the following
jointly before advancing the new index.

1. Higher source coverage in the top four than Rare with the
   source present, including a positive lower 95% bound.
2. Lower Guard cost than Rare on the present trials, including
   a positive lower bound on paired savings.
3. Present Guard savings over Suffix at least 0.005 bits per
   target, with a positive lower bound.
4. Absent excess Guard cost over Suffix under 0.005 bits per
   target, including the upper bound.

A point miss is negative. An interval miss alone is inconclusive.
Use 5,000 paired bootstrap draws of the same 1,536 stories, seed
3606, with banks fixed as in F360. Other comparisons are
descriptive. Replay model outputs and independently check the
paths, decisions, read costs and paired contrasts on CPU.
