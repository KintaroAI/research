# F348 · Can a reader find a story across 32 missing subwords?

In [F342](../00342-subword-resume/README.md) the first observed
subword identified 7,923 of 8,192 immediately preceding records in
groups of four. Does choosing the right record still improve future
predictions when 32 intervening subwords are missing? Change only
record age on paired stories. Keep models frozen, original text
available, all future targets hidden and the closed exam sealed.

## Fresh paired histories

* Read distinct TinyStories documents in source order from open
  shards 42–45, checking F235 shard identities. Exclude canonical
  matches in 00–41 and 49 and earlier F228/F235/F242, F325 and F329
  cases including pilots and fillers. F333 and F342 used 39–41.
* Use the F257 tokenizer. Draw one 224-ID span uniformly per
  sufficiently long document with at least one omitted ID on
  each side (seed 3481). Discard spans with blank lines. With
  zero-based, end-exclusive indices, store the 64-ID record
  `[32:96]` in Adjacent and `[0:64]` in Gap32. Both see the
  identical query `[96:192]` and predict `[192:224]`.
  Hide `[64:96]` completely in Gap32, without a placeholder,
  position skip or boundary marker.
* Reject repeated 64-ID records across either condition, duplicate
  queries and exact F257 training hits on either record, the query
  or the query plus its targets. Stop at the first shard with 8,704
  eligible examples. If there are too few after shard 45, stop
  unqualified. No selection for topics, score, clues or repeats.
* Randomize into 128 pilot and 2,048 report quartets with four
  arrival positions each (seed 3482). In each quartet independently
  resume each story once. Shuffle trials globally (seed 3483).
  Keep assignment identical between conditions. Selectors receive
  the four records and anonymous 96-ID query. They see no trial
  number, labels, other queries, other condition or past choices.
  Exchanged queries are a separate control. Reuse the F342 tie,
  exchange, bootstrap and order-check seeds 3424–3427.

## Which record to open?

Reuse the [F342 selectors](../dev/resume_probe.py) and frozen F258
reader. Choose once, then concatenate the chosen 64 IDs directly
to the 96 observed IDs. Score the 32 new IDs with earlier true
targets visible, using the original BF16 forward on GPU 1.
Reproduce all fixed reads and check direct mixed calls. The
primary comparison uses **Gap32**. Adjacent measures opportunity
in the same stories and sensitivity to the missing span.

* **Trigram**, primary, compares sets of case-folded character
  triples by Jaccard overlap. **Swap** exchanges queries randomly
  across paired quartets before selection. Read the original query.
* **Recent** takes the last arrival. **Random** averages all four
  fixed choices. **Located** receives the actual address.
  **Suffix** sees only the 96-ID query.
* **Float** and **Sign** reuse F325 cosine and 384-bit keys.
  **Index** and **Peak** use the F342 three-probe and exhaustive
  lexical controls from a suffix-only next-ID forecast.
* **Likelihood** selects the cheapest continuation under F258 using
  the already observed 96 IDs. Compare its first observed ID alone,
  its first 32 IDs and all 96 IDs for both address and later prediction.
  These nested variants share the full score table. Verify the first
  cost by one query-free distribution per record using the original
  BF16 shape and 31 dummy trailing IDs. Use original tie priorities.

## Stop and decide

Require the source and byte alignment checks, distinctness, no
training hits as specified, exact paired suffixes and targets,
balanced positions, unchanged models, F325 reference scores and
keys, invariance to trial reordering and replacing other queries,
causal predictions and agreement with supplied-location inputs.
A 32-ID gap may make even the correct record harmful.

**Stop before report scoring unless both conditions pass.** In each,
over all 512 pilot continuations, Located must save at least 0.02
bits per new ID over Recent and strictly improve over Suffix.
Keep the same gate even if Adjacent passes easily. Stop on failed
checks, nonfinite outputs, inconsistent replay or a command over
30 minutes. Record a failed pilot without changing the sample.

In Gap32 require positive lower paired 95% bounds for Trigram
address gains over 25% and Swap and for bits saved over Recent,
Random, Swap and Suffix. Any nonpositive point estimate is negative.
Otherwise an interval reaching zero is inconclusive. Use 5,000
paired resamples of intact exchange pairs of quartets. Show both
conditions, differences in address recovery and in bits across
the missing span, first unseen ID costs and compute costs. All
additional contrasts are descriptive. Replay and independently
recount on CPU. A successful result applies to one short omission,
four stories and synthetic TinyStories text.
