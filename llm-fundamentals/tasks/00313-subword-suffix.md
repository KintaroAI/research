# F325 · Can a remote read pay for its place?

[F323](../00323-subword-deploy/README.md) reopened the right names
with a supplied address but lost 0.141 bits per ordinary target against
recent text under learned selection. [F301](../00301-subword-retrieve/README.md)
had 337 of 512 cues in two slots. Here keep 96 recent subwords instead
of 32, retain one 64-ID slot, balance three possible locations and
use exact text throughout. The frozen F258 reader has 160 contiguous
positions under each competing policy. No training. This changes the
history and probes, so compare policies inside this study.

## Open cases

* Use F257's tokenizer and fresh examples from the open TinyStories
  shards 36–45 in order. Use F235's manifest. Exclude canonical stories
  from shards 00–35 and 49 and all F235 pilots and cases. Deduplicate
  selected documents, prior F228/F235/F242 name templates and new
  templates. Keep the first eligible story per template. F235 previously
  scanned these shards for much longer examples.
* Find a whole first name followed by the same name, using F158's eight
  same-length pairs. Require a single token for each possible name at
  both positions, a single first spelling and no alternative in the
  preceding story, and identical other IDs under all four substitutions.
  Prefer the longest qualifying gap in a story. Stop the context before
  the second spelling. Keep the last 288 IDs. Fill any earlier space
  with a distinct unrelated story ending in two newlines. Allow no
  competing occurrence of either spelling in the filler. Group by
  96–159, 160–223 or 224–287 intervening IDs. The earlier name occupies
  exactly one block outside the protected suffix. Keep natural order.
  [F235](../00235-deep-names/README.md) found too few very long gaps
  to balance all seven locations of a 544-ID test.
* Each shard contributes the same count to each band, limited to 32 per
  band per shard. From all eligible shards take the first 136 per band,
  or the first 104 or 72 when fewer are available. Reserve eight per
  band for qualification. Stop below 72 in any band. No model scores
  enter selection. Include each story once.
* Score 32 following IDs for each of two panels. Take 1,024 independent
  distinct stories with a contiguous 288-ID history and 32 targets.
  Use a seeded interior start where possible, uniform over legal starts.
  For another 1,024 use an unrelated older history ending with a story
  separator, with the entire new story so far inside the protected
  suffix. Its first 96 IDs supply the suffix, followed by 32 targets.
  This control has no designed remote clue. Take 32 extra pilots each.
* Before scoring remove exact training matches in F257 for name queries
  (96 IDs), either version of the 64-ID clue block, or the 128-ID
  natural suffix and target. Use all aligned offsets and verify matches
  directly. Draw replacements in source order, retaining the above
  balance and separation. Record counts. Other pieces may recur.

## One retrieval per history

Pass only the history to each selector. Rank the three 64-ID records.
Supply exactly one, followed by the 96-ID suffix. Generate neither
separators nor skipped-position markers. Use the same frozen reader
and original subword IDs. Seeds 3251–3254 for sampling, sign planes,
tie priorities and intervals. Share tie priorities across both variants.
Bind all rankings before scoring. Give earlier true targets only to
later positions of the natural evaluation. Score names both ways.

1. **Recent** always takes the latest block. **Random** averages over
   the three fixed choices, identical within a name pair.
2. **Sign** stores 48 bytes per address. Freeze the F289 Both writer
   and projection with separate F301 validation centers for 16 and
   64 IDs. Average the six centered 16-ID vectors for the query.
   Project both sides onto the same 384 Gaussian directions and count
   matching signs. **Guard** is primary. Prefer Recent until the best
   older key wins by at least 20 sign matches (just over two standard
   deviations of 384 independent fair bits, a heuristic only).
   **Float** uses the unquantized centered cosine.
3. **Trigram** ranks by Jaccard similarity on case-folded character
   trigrams of decoded blocks and the full suffix, replacing partial
   UTF-8. **Intro** takes the last block containing a word immediately
   following "named" or "called" in this history. Fall back to Recent
   if absent or the word is in the suffix. This is an informed shortcut.
4. **Likelihood** uses F258 to price the 96 observed suffix IDs
   conditioned on each candidate alone. Switch only when an older
   record saves at least three bits over Recent. Count all three reads.
5. **Full** uses all 288 positions. **Suffix** sees just the latest 96.
   **Located** receives the correct address for names as a diagnostic.

## Gates and decision

Check CPU eligibility, exact token and spelling reconstruction and
reference identities. Reproduce a fixed subset of F301 keys and F293
F258 reader estimates on GPU 1 (RTX 4090, BF16 autocast). For each
eight-pair pilot band, require Located to win at least twice under both
edits. Require Suffix to have zero wins and no change. On each group
of natural pilots, F258 with all text must beat a uniform distribution.
Change a candidate and require unaffected keys to stay fixed. Corrupt
later inputs to check first-target causality. Stop on any failed gate,
nonfinite outputs, wrong score, insufficient cases, changed weights,
inconsistent replay or a command exceeding 30 minutes.

Count a win if the preferred name follows both edits strictly. Count
address coverage under both edits, wins with identical addresses,
cost in bits per natural ID, reader positions, bytes retained and
scanned, synchronized elapsed cost of indexing, querying and reading.
Time batches on the actual hardware. Concurrent work may affect elapsed
cost, so infer no speed advantage from this run. Give reader access to
exact text with conceptual fixed 14-bit payloads and record the actual
uint16 costs separately.

For Guard versus Recent require the lower paired 95% bound above zero
for the change in win rate, and above −0.01 bits saved per target for
**each** of the two natural panels. The latter matches F323's cost
tolerance. Use 5,000 paired resamples of intact stories, stratified by
gap for names. Restart seed 3254 for each comparison. Success requires
all three bounds. A point estimate missing any margin is negative.
Otherwise classify as inconclusive. All other comparisons, including
the same margins for the controls, are descriptive. Require a fresh
confirmation before adopting a result. Independently recount on CPU
from archived examples and scores. The closed exam stays sealed.
