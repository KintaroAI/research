# F342 · Which story resumed?

[F329](../00329-subword-recall/README.md) selected cases with repeated
words. [F333](../00333-subword-wordindex/README.md) had very few
same-story opportunities once the recent window was long enough.
Instead interrupt four ongoing stories. Can the protected suffix
identify which older record to read and help the next prediction?
Vary only the selector. Freeze all models. Use exact text, with no
training, generated clues or access to the closed exam.

## Open histories

* Draw distinct complete TinyStories documents from open shards
  41–45 in source order. Exclude canonical matches in 00–40 and
  49 and the previous F228/F235/F242, F325 and F329 cases including
  pilots and fillers. Verify with F235's shard identities and F257's
  tokenizer. F333 drew its documents from 39 and 40.
* From each sufficiently long story draw one 192-ID window uniformly
  with at least one omitted ID on each side, seed 3421. Discard any
  blank line within the window. Check for duplicate 64-ID records and
  96-ID queries. Exclude exact F257 training hits on the record, the
  query or the query plus targets. Stop at the first shard with enough
  eligible distinct examples, or stop unqualified if fewer than 8,704.
  No selection for repeated words, topics, model scores or quality.
* Use 128 pilot quartets and 2,048 separate scored quartets. Shuffle
  documents into quartets and four arrival positions, seed 3422.
  In each quartet place the four opening 64-ID records in memory
  and then, in independent trials, resume each thread once. Keep its
  following 96 IDs as the protected suffix. The next 32 IDs are only
  for scoring. No synthetic boundary, ID or cue marks the source.
* Shuffle all trials globally with an independent seed (3423). Keep the
  permutation, quartet IDs, story positions and answer addresses with
  the evaluator. Give selectors no trial number or other queries,
  no state across trials, and no way to solve a joint assignment.
  Draw tie priorities independently with seed 3424. Verify equivariance
  under another permutation and identical choices when replacing other
  queries. Keep control exchanges separate from individual scoring.

## Select once per query

1. **Trigram**, primary. F325 case-folded character trigrams, Jaccard
   overlap of each record with the complete suffix. Break ties using
   the shared independent priorities. **Swap** scores the same bank
   with a query from a paired independent quartet. Exchange quartets
   and pair their four queries at random with seed 3425, using no label
   matching. Always read the original suffix.
2. **Recent** takes the last arrival. **Random** averages over the
   four fixed choices. **Located** gets the true address and provides
   the uninterrupted 160-ID control. **Suffix** sees 96 IDs alone.
3. **Sign** and **Float** use the frozen F325 selectors. Center the
   projected F289 Both keys by their respective F301 validation means.
   Compare a record with the average of six 16-ID suffix vectors by
   384 matching signs (48 bytes per record) or full cosine. No learned
   gate or refitting.
4. **Peak** uses a frozen F258 suffix-only forecast. Choose the record
   holding the most probable eligible ID absent from the suffix, with
   smaller ID and then nearer record breaking ties. Use F333 lexical
   eligibility, checking word boundaries inside each record, excluding
   its final ID. **Index** caps lookup at three predicted vocabulary
   IDs. On no hit choose Recent. **Likelihood** chooses the record
   minimizing the F258 cost of the already observed suffix, charging
   the three F325 32-position reads per record.

Keep the selector choice fixed through all 32 predictions. Bind all
choices before scoring report outcomes. Use frozen F258 terminal with
BF16 forward on GPU 1. Feed exact selected text then the exact query at
160 positions. Give later predictions only earlier true targets. Score
all fixed reads and check direct mixed reads against this cache.

## Stop and decide

Check original source alignment, distinctness, training exclusions,
balanced addresses and pilot separation. Reproduce previous forecasts
and key bytes. Check the selectors without trial metadata, confirm
order and other-query invariance and alter later inputs to check
causality. Ensure all supplied-location inputs recover the complete
true 160-ID history.

**Stop if the 128 pilot quartets fail.** On all 512 continuations
require Located to save at least 0.02 bits per target against Recent
and strictly improve on Suffix. Use all 32 positions. No change to this
gate, the sample or settings after seeing the pilot. Stop also on
nonfinite output, failed checks, changed models, inconsistent replay
or a command over 30 minutes.

Measure correct address and mean bits across 32 targets. Require
positive lower paired 95% bounds for Trigram address gain over 25%
and over Swap, and for bits saved against Recent, Random, Swap and
Suffix. Use all six together. Nonpositive point estimates are negative.
Otherwise a missed confidence bound is inconclusive. Use 5,000 paired
resamples of whole exchange pairs of quartets with seed 3426. Show
first-ID costs and every other selector descriptively. Report observed
storage, the extra forecast and likelihood reads, synchronized elapsed
work and remaining limits. Verify by replay and separate CPU recount.
