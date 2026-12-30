# F352 · Can a reader find one older story among thousands?

[F348](../00348-subword-gap/README.md) selected earlier records
across 32 missing IDs from four ongoing stories. Pricing the whole
observed suffix found 97.45% of sources, but that would require
three scoring passes for every candidate. Apply the balanced
[F339 tree](../00339-subword-indexscale/README.md) to F348 sign
keys. Can scoring four finalists improve actual future prediction,
including when the story is missing from memory?

Use only F348 Gap32 open stories. No training, new corpus, tuning
on evaluation or access to the closed exam. This is reuse of
already scored cases, with a new decision and new distractors.

## Paired available and missing memories

Use the F348 records in arrival order, keeping the first 512 pilot
stories separate. Each candidate holds 64 IDs. Each query sees 96
IDs after a 32-ID omission. The final 32 IDs are prediction targets,
hidden while choosing. No bank stores a query or its targets.

* Split the **report** stories into two groups of 2,048 active
  stories, A and B, followed by 4,096 shared distractors. Form two
  **6,144-record banks**, A plus the shared records and B plus the
  same shared records. Test each of the 4,096 queries against both
  banks, once with its source present and once with it missing.
* For **384-record banks**, divide A and B in parallel into eight
  contiguous groups of 256. Use each group with 128 shared
  distractors, taking successive disjoint 128s in arrival order
  starting at the first shared record. Test the same active
  queries against the two banks for their group.
* For the separate **pilot**, use 128 A, 128 B and 256 shared
  records to form two banks of 384. No shared record serves as
  a query. Keep the order of stories inside the F348 split for
  assignment. Randomize bank positions and trial order with seed
  3521 on the pilot and 3522 on report data. Store assignment and
  labels with the evaluator. Give no source, support flag, trial
  number or information about other decisions to search or pricing.

## Four finalists

Reuse the F325 frozen centered Float and Sign keys from F348,
including the average of six 16-ID subkeys for each query. Store
384 signs per record in 48 bytes, separate from the original text.
Represent them as unit vectors with coordinates ±1/√384 for
building and following the tree. The key format differs from
F339's dictionary codes. Keep its topology and width-16 search.

1. **Grouped** (primary). Balance records by the F339 binary
   partition, down to groups of three. Store each non-root node's
   normalized sum in FP16. Expand children of the best 16 surviving
   nodes at each level. Score the 48 visited records by Hamming
   agreement. No full scan on this path.
2. **Order** keeps the same bank positions, occupancy, vector
   count and search, grouping consecutive records.
3. **Sign**, **Float** and **Trigram** scan all records using
   Hamming agreement, cosine and Jaccard of case-folded character
   triples. They provide references for approximate retrieval.
   Do not pass their results to either tree.
4. Use the F339 stable visit tie rule inside each tree. Resolve
   final record ties by lower bank address. Keep the best four
   distinct records. Log original first choice and source coverage
   before consulting F258.

## Use or refuse

Apply the same decisions to all five lists. **First** opens the
top-ranked record without checking. **Price** chooses the candidate
that gives the lowest F258 cost in bits to the 96 already observed
IDs. Break ties by the earlier rank. **Guard** takes Price, then
checks whether that record lowers the cost of the last 64 observed
IDs, compared with using just the observed prefix. Require a
strict total saving greater than log₂(bank size) bits to open.
Otherwise use the suffix alone. This is a fixed heuristic charging
the length of an address. It carries no calibrated guarantee.

Use the same BF16 F258 forward on GPU 1 as in F348. Price each
candidate in three calls on groups of 32 observed IDs. Use two
suffix-only calls starting at observed ID 33 for the Guard reference.
Keep one decision for all 32 later predictions. Append true preceding
targets in order. Evaluate **Suffix** and the correctly **Located**
read as references. Never give Located to a selector. Only the
present condition has a valid address.

## Stop, score and check

Verify F348 hashes, pilot separation, paired records, queries and
targets. Reproduce stored F348 keys and reader costs. Require
Located to save at least 0.02 bits per target over Suffix on the
256 pilot stories, and again check the paired F348 alignment. Verify
true and absent labels, no other passage leakage, high-width exact
lookup on a small bank, a deliberately broken index or query,
stable ties, bounded paths, support-blind choices, direct recomputation
of the price and refusal, exact suffix fallback and decision edges.
Stop on setup failure, nonfinite scores, failed replay, or a command
over 30 minutes.

Primary at 6,144 records on the paired 4,096 stories:

* Grouped must include more true sources in its top four than Order,
  with a positive paired lower 95% bound.
* With a source, Grouped Guard must save at least 0.005 bits per
  new ID over Suffix, with a positive paired lower 95% bound.
* Without a source, require Grouped Guard's excess cost against
  Suffix to be below 0.005 bits per new ID including its paired
  upper 95% bound. This allows small losses in exchange for retrieval.

Require all three. A point miss is negative and an interval miss
alone is inconclusive. Use 5,000 paired bootstrap draws of the
1,024 active F348 quartets (seed 3523). Keep both support conditions
together. The intervals condition on fixed banks. Report first and
final address, top-four coverage, rejection, opening an absent story,
bits on all trials and costs. Show the same alternatives at 384 as
descriptive comparisons. Separate static construction, query vectors,
candidate scoring, original text and reader calls. Replay and
independently recount choices, scores, intervals and decision.
