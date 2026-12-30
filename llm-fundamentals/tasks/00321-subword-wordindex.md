# F333 · When should the reader open one older record?

[F329](../00329-subword-recall/README.md) found the right record 87.9%
of the time when the next word was known to occur uniquely in one of
three. In unrelated histories lookup cost 0.023 extra bits. Test a
bounded inverted index with explicit abstention on ordinary input.
Use the frozen F258 terminal reader throughout. No fit, no closed exam.

## Natural histories

* Preserve whole TinyStories documents and their order from open
  shards 39–45, joined by two newlines. Use F235 hashes and F257's
  tokenizer. Exclude normalized documents from 00–38 and 49, previous
  F228/F235/F242 cases, all F325/F329 sources and duplicates. Inspect
  no future labels for selection. Record exclusions.
* Accumulate disjoint bundles of whole stories to at least 2,848 IDs.
  From each take 2,593 consecutive IDs with a uniform start in 0–255,
  seed 3331. Make eight forecasts 64 IDs apart, each after 2,144
  observed IDs. The next decision receives the true intervening text.
  Retain every exposure, including punctuation, skips and failures.
  Use the first 2,048 independent bundles only for pilots. Report on
  8,192 further bundles (65,536 exposures). Count exact 96-ID suffix
  matches in F257 training. Stop above 1% in either partition.
* Evaluate histories ending at the identical cuts with 1, 2, 4, 8, 16
  or 32 earlier records of 64 IDs and a protected tail of 96. Thus 32
  records usually cover multiple unrelated stories. Report same-story
  opportunities and cuts where all older records are from other
  stories using source metadata only in the evaluator.
* Reuse F329's 768 conditional repeats and F325's 384 edited pairs
  at three records to measure the price of declining a lookup.

## Decisions from observed data

Use one suffix-only query from F258. Rank candidate IDs by descending
next-token probability, breaking ties by smallest ID. Apply F329's
whole-word spelling, capitalization and training-frequency tests.
Exclude IDs observed in the suffix. An occurrence is valid only if
its boundaries are visible. Require leading space at the first token
of a 64-ID record when the left neighbor is unavailable. Use that
same restriction at all record starts. The first observed ID after a
record can establish its final word's end.

Build a direct-address table from ID to its latest valid older position,
plus the preceding occurrence for a singleton diagnostic. For shorter
banks, ignore positions before their start. Lookup by one fixed address
per ID, independent of the size of that ID's posting list. Account for
construction, storage, vocabulary scoring, misses, metadata and reads.

1. **Index** looks up the top 1 + ceil(log2 N) eligible vocabulary IDs
   at N records. The first hit wins, otherwise use Recent. Count the
   budget including failed probes. Compare to **Peak**, an exhaustive
   scan of valid occurrences with identical ID and recency ties.
   Every successful Index lookup must return Peak's ID and address.
2. **Margin** takes the hit only if its probability is at least 0.05
   and twice the runner-up. Conservatively use the maximum of the
   second hit and the first unprobed vocabulary probability as runner-up,
   treating absent values as zero. **Boundary** rejects the winning ID
   if a later observed blank-line separator exists. Keep its most recent
   location during indexing. Never give the selectors true story IDs.
   **Guard**, the primary arm, requires both conditions. On any refusal
   use the full recent 160 IDs. No retuning on the natural panel.
3. **Mass** totals all eligible ID probabilities per record, counting
   each distinct ID only at its latest occurrence. **Unique** uses
   Peak restricted to singletons. **Capital** counts eligible initial
   capitals at their latest occurrences. Prefer Recent and then nearer
   records on aggregate ties. **Swap** uses Index with another bundle's
   forecast, preserving masks and reading the original suffix. Pair
   bundles by seeded permutation (3332), matching offsets. Apply the
   same swap to intact F329 examples or whole F325 edit pairs separately.
4. **Recent** uses all 160 consecutive IDs. **Suffix** uses 96.
   **Full288** is a longer-window reference on the natural sample.
   **Located** receives the next true ID and selects its most recent
   eligible occurrence in the current story if available, otherwise
   Recent. Evaluate its advantage separately on opportunities.
   Located is a diagnostic. Use exact IDs for all records. Supply one
   record then the original suffix at contiguous positions, no markers.

## Setup and decision

Authenticate the previous inputs, documents, nonoverlap, cuts and
counts. Reconstruct the exact inputs and story starts. Verify F329
forecasts and 160-ID readouts. Test planted hits, duplicates, ties,
empty candidates, exhausted budgets, threshold boundaries and swapped
partners. Check a real mixed read and fixed-record scores. Alter older
records and require unchanged suffix forecasts.

Before scoring, qualify the room for improvement. Require at least 16
natural pilot opportunities with a valid latest earlier occurrence in
the same story before the 160 recent positions, outside the suffix.
At these opportunities the supplied address must save at least 0.10
bits per target over uninterrupted Recent on average. Require Recent
to beat uniform overall. Report the unconditional supplied-address
gain as well, including all other cuts. If this fails, stop and report
the available headroom. Stop on failed checks, nonfinite estimates,
model changes, replay mismatch or a command exceeding 30 minutes.

Primary comparison at 32 records. Require the lower paired 95% bound
on Guard bits saved over Recent to exceed zero over **all** exposures
and separately on the natural opportunities. Require the upper bound
on its additional cost below 0.01 bits on cuts where earlier records
are from other stories. Use 5,000 paired draws of whole exchange pairs
of bundles with replacement, seed 3333. For subgroups divide by all
included exposures in each draw. A nonpassing point estimate on any
criterion is negative, passing estimates with a missed bound are
inconclusive. Other comparisons and lengths are descriptive.

Report exposure counts, probes including misses, hit and fallback rates,
nonrecent reads, exact consulted locations, next-ID loss and actual
elapsed costs. On conditional repeats report correct addresses and
next-ID cost. Count paired name wins, address changes, hits under both
spellings and wins where neither spelling gets a hit, on all pairs.
An optional CPU or GPU evaluation of all choices from shared readouts
must reproduce selected exact inputs. Independently audit on CPU.
Bounded address probes still require vocabulary work, retained data
and index maintenance. Do not infer end-to-end speed or a universal
long-context gain.
