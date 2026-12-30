# F360 · Find a passage after longer interruptions

[F352](../00352-subword-storybank/README.md) searched 6,144 stories
and checked four passages with a frozen reader. For 72% of available
queries the correct passage missed the four. Can a small number
of rare textual matches complement these learned addresses?
Compare three ways of producing exactly four finalists. Keep
the F352 ranking check and refusal threshold fixed. Use open
stories, frozen models and no access to the closed exam.

## Fresh stories, fixed questions

Read only F235-pinned open TinyStories shards 46–48 for new cases.
Exclude canonical matches in 00–45 and 49, and F228/F235/F242,
F325 and F329 cases including pilots and fillers. Shards 43–45
are used only for canonical exclusions. Reject blank lines, repeated
documents, repeated 64-ID records or 96-ID queries, and exact F257
training matches on any record, query or query plus targets.

* Scan in source order. From documents with at least 290 subwords
  draw one uniform interior 288-ID window. From stories with at
  least 194 IDs, draw one uniform interior 64-ID distractor.
  Both require material on both sides. Use independent random
  streams 3601 and 3602. Give active stories priority and remove
  them from distractors. Take the first 1,792 qualified active
  and 24,064 distinct distractors from the first complete shard
  prefix with enough stories. Stop if insufficient after 48.
* Independently shuffle the two collections with seed 3603.
  For each active story, zero-based, take the observed 96 IDs at
  `[160:256]` and score 32 new IDs at `[256:288]`. For each gap
  g in 0, 32 and 96 put the 64-ID record `[96−g:160−g]` into
  memory. These are separate conditions. Supply no missing text,
  gap marker, story number, query order, address or support flag.
  The record's content moves as well as its distance.
* Pilot on 256 active queries (groups A and B of 128) with
  256 shared distractors, forming two banks of 384. For the
  separate report panel use 1,536 active queries (two groups
  of 768), first with 5,376 and then 23,808 shared distractors.
  Each bank holds one group plus the same shared records, for
  totals of 6,144 and 24,576. A and B each serve every query.
  Thus each question has an available and a missing trial per
  size. Shuffle memory and trial rows separately with seed
  3604 for the pilot and 3605 for the report. Keep placement
  fixed across gaps. Changing support swaps a whole group.

## Narrow to four, then use the F352 decision

* **Grouped** uses the F352 384-bit signatures of each 64-ID
  record and the six-part query. Apply the balanced width-16
  tree and rank the 48 visited records by Hamming agreement.
* **Rare** uses literal IDs. Represent a record or query by the
  set of its single IDs and ordered adjacent ID pairs containing
  at least one ASCII letter in the underlying text. Use keys
  `t` for singles and `10000 + 10000·a + b` for pairs.
  Count document frequencies in each bank. Per key keep up to
  ceil(log₂ N) distinct addresses in bank order. Look up the 16
  least frequent present keys from the observed query, breaking
  ties by lower key. Make the union of their retained addresses.
  If fewer than four, fill with the lowest unused bank addresses.
  On that subset alone score the sum of log₂((N+1)/(df+1)) over
  all distinct shared query keys. Prefer higher score, then lower
  bank address. Report posting visits, unique records scored
  and any fills. No full ranking of all records on this path.
* **Mixed**, primary, alternates the Grouped and Rare lists
  beginning with Grouped. Remove duplicates keeping first
  occurrences and take four. This costs both searches.
* Compare direct First, Price and Guard as in F352. Price picks
  the finalist giving the lowest summed cost over all 96 observed
  IDs, breaking ties by the earlier rank. Guard opens it only if
  it saves strictly more than log₂ N bits over the observed
  prefix alone on the last 64 observed IDs. Otherwise keep
  only the suffix. This check reuses selection evidence.
  Bind all decisions before target prediction.

Score on the frozen BF16 F258 reader on GPU 1. Concatenate an
opened passage directly before the query. Score 32 new IDs with
earlier true targets visible. Compare with the 96-ID **Suffix**,
supplied correct **Located** for each gap and the uninterrupted
**Full** 256-ID reference. Full receives all omitted text.
Show separate costs for preprocessing, building the indexes,
query preparation, search, pricing, refusal and conditional final
prediction. Time actual batched work for each method, including
both searches in Mixed, and charge the price of original text
and shared model components separately. No speed target.

## Qualification and decision

Verify source hashes and token alignment, disjointness, paired
history and support, F352 features and decisions, exact retrieval
at full tree width, known lexical hits, rare-key ties and caps,
first-choice perturbation, query order invariance and causal
future scoring. Direct conditional reads must match selecting
cached Price and Suffix losses. **Stop** if on all 256 pilot
stories either Full or any Located condition fails to save at
least 0.02 bits per new ID over Suffix. Also stop for failed
reproduction, nonfinite scores, failed setup, or a command over
30 minutes. Report setup failures without changing gates.

The primary comparison uses **24,576 records and 96 missing IDs**.
For Mixed require all of the following on the paired 1,536 queries.

1. Greater top-four source coverage than Grouped, including a
   positive paired lower 95% bound.
2. With the source present, Guard saves at least 0.005 bits
   per new ID over Suffix, with a positive lower bound.
3. In the same present trials Guard saves more bits than
   Grouped Guard, including a positive lower bound.
4. With the source absent, excess Guard cost over Suffix
   stays below 0.005 bits, including its upper 95% bound.

Any point miss is negative. An interval miss alone is inconclusive.
Use 5,000 paired bootstrap resamples of the 1,536 active stories
with seed 3606, holding the banks fixed and pairing support, size,
gap and technique. Other contrasts are descriptive. Show retrieval,
acceptance, correct openings, damage from absent records, savings
and remaining utility relative to Full and Located. Replay all
saved predictions and independently recount on CPU.
