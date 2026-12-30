# F329 · Can the reader's own forecast identify an older record?

**Frozen diagnosis, no training.** In [F325](../00325-subword-suffix/README.md)
294 of 384 name cues fell at position zero or two of their own
story, allowing a boundary shortcut. Try interior histories and ask
whether a forecast from 96 recent IDs locates the single older
64-ID record containing the next token. A correct address does
not establish that an unrestricted reader benefits. Keep ordinary
prediction and the original F325 stress cases separate. Use only
open data. No closed exam access.

## Fresh histories

* Use F257 tokens from TinyStories shards 36–45. Exclude normalized
  stories from shards 00–35 and 49, F228/F235/F242 name examples
  including pilots, and every F325 source including fillers. Verify
  original sources with F235 hashes and check exact training overlap.
* Use one example per story. Draw 288 preceding IDs wholly inside
  the story, with at least one earlier ID omitted and no blank-line
  separator in the window. Reject exact F257 train matches for the
  cue's 64-ID block or the 96-ID query. Require the next token to
  stand for one whole English word of at least three ASCII letters,
  lowercase or initial capital followed by lowercase, with optional
  leading space and outside the 100 most frequent training IDs.
  Use raw token identity. Confirm both ends at word boundaries.
* Require exactly one occurrence of that ID in the 288 observed
  tokens, itself a whole word, in the first 192. Apply the same
  observed-history filter to all candidate IDs. Every one of the
  three records must have an eligible ID. Keep the chronologically
  first eligible instance per story. No model quality filter.
* Consider shards in source order. Stop collecting after at least
  320 prospects per location and case, or all ten shards. Take
  288 examples per location after overlap checks. Target 144 per
  capitalization. If necessary reduce capitalized count equally
  across locations in multiples of 18 and fill with lowercase.
  Stop if there are too few. Reserve the first ninth per cell
  as pilots, leaving 256 report histories per location at gaps
  96–159, 160–223 and 224–287. Keep history and query examples
  distinct. Report all exclusions.

## Choose without the answer

Use F258 terminal with frozen weights and BF16 forward on the 4090.
Compute one full next-ID distribution from only the 96 observed suffix
IDs. **Mass** adds the probabilities of distinct eligible IDs in
each record and opens the highest total, even if very small. Keep
the suffix unchanged. Never tell the selector that there is an
answer or which words could be the answer. All methods bind their
rankings before scoring. Use shared random tie priorities, seed
3291. Give both spellings of a name pair the same priority.

Compare these controls on the interior panel.

1. **Recent** always takes the latest record. **Random** averages
   the three fixed choices. Report all fixed choices.
2. **Count** totals eligible IDs and **Capital** counts initial
   capitals among them. **FirstCap** picks the first eligible capital
   in order or Recent if none. **Frequency** sums training counts.
   **Rarity** sums negative log training probabilities with add-one
   smoothing. **Intro** uses F325's “named” or “called” rule.
   **Trigram** uses F325's character Jaccard rule.
3. **Swap** keeps the candidate masks but exchanges distributions
   between unrelated histories. Sort by visible final punctuation
   class (sentence end, clause break, other), shuffle within class
   with seed 3292 and pair neighbors. No matching by address or label.
   A leftover may cross a class boundary. Report how many do.
4. **Peak** ranks by the largest eligible probability, as a separate
   variant. **Located** uses the true address. **Full** and **Suffix**
   change reader lengths. These four are diagnostic.

Read the selected exact record followed by the original suffix,
160 contiguous positions. Count correct addresses and measure
bits on the next true ID. Score all three fixed records and gather
the identical reader input by chosen address. Verify a direct
mixed-address read. Show breakdowns by distance and capitalization.

## Checks and decision

Before scoring, independently check eligibility, source identity,
tokenization, counts, overlaps, label uniqueness and pilot separation.
Reproduce F325 estimates and its reader fingerprint. For 32 pilot
histories per band require Located to save at least 0.10 bits over
Random on average in each. Test a synthetic one-hot forecast on real
pilot masks and require exact retrieval. Replace the old records
and require suffix probabilities to stay fixed. Test that swap
has no fixed points and all decision boundaries are strict. Stop
on any failed gate, nonfinite estimate, changed weights, failed
replay, or any single command exceeding 30 minutes.

For Mass require positive lower paired 95% bounds in both address
rate gained and bits saved against **each** control in 1–3, including
each fixed position. Require all comparisons together. Resample
whole swap pairs jointly 5,000 times, seed 3293. A nonpositive
point estimate on either metric against any control is negative,
positive estimates with any lower bound at or below zero are
inconclusive. All other comparisons are descriptive. Replay
on GPU and recount separately on CPU from archived forecasts,
inputs and fixed-address readouts.

## Transfer without changing the rule

Use F325's original 384 edited pairs and both 1,024-case ordinary
panels. No answer list enters selection. Report Mass, Peak, simple
controls, exact recency, F325 Guard and a story-start rule. Use
the latest blank line, taking the record containing the following
first token, or a variant offset two IDs later. Fall back to Recent
for an absent boundary or an offset in the suffix. Count F325's
strict paired wins, correct addresses under both edits, switches
between edits, and 32-target ordinary losses. Report exact eligible
cue coverage. F325 can have different leading spaces on the two
mentions. Sum over raw IDs throughout.

Use paired whole-example 95% intervals on Mass versus Recent for
ordinary bits and name wins. Compare both extra ordinary costs
with F325's 0.01-bit tolerance before considering use. Report
positions, retained and scanned bytes, the extra reader pass and
actual synchronized elapsed costs with concurrent GPU work. No
claim about compression, speedup or safe deployment from this
conditional test. Record follow-ups separately.
