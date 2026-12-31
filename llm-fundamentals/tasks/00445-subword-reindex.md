# F457 · Search and usefulness across six writing dates

[F417](../00417-subword-vintages/README.md) found that reading an
old message by address can survive an update even while search
collapses. [F442](../00442-subword-lifespan/README.md) tests
known addresses across six writing dates under four practice
rules. Test the missing steps here. How much can be found and
read? Can a separate index preserve next-word benefits?

## Same stories at every writing date

Wait for F442's full verification. Use its frozen checkpoints G0
to G5 on all four paths. Write all 2,048 F437 records with each
checkpoint once and keep the resulting roots and search keys fixed.
G0 through G2 share checkpoints across paths. Later writers are
specific to First, Latest, Bookends or Rotate. Read each packet
with its path's G5 decoder. Use no training or closed data.

Reproduce F437's full panel. Each bank holds 768 earlier passages
of 64 subwords and 256 distractors. Each question observes the
next 32 subwords and predicts 32 later ones. There are 1,536
stories in two banks. For rotation r, assign question i's earlier
passage writing date (i + r) mod 6. Assign remaining distractors
the same cycle in ascending bank slot order within each bank.
Repeat for all six rotations. Every question has its own target
at every writing date. Queries run against their own bank and
the other bank, where their passage is missing. Report missing
outcomes by the date of the excluded source. Hold observations,
truth, bank membership and slot order fixed. Routes see no labels,
dates, availability flag, addresses of true answers or future text.

## Compare four indexes

* **Saved** keeps the search keys created with the original writer
  at each date. Query with the final G5 model.
* **Refresh** decodes each immutable root through G5 then writes
  new G5 keys from whatever text comes out. Keep the same root
  and G5 query. Count the work to refresh all records.
* **Fixed** freezes F411 Pair's G2 learned index. Apply that same
  key function at every write to the actual text, and to every
  query. Reading still uses G5. Charge the frozen address model.
* **Lexical** uses postings built from distinct subwords containing
  an ASCII letter when records are written. Score overlap by
  inverse document frequency as in F437. Document the cost of
  retaining this separate signal about the original text.

For learned search use the F430 mean of four projected 16-ID
parts, two independent parts for the query and FP64 cosine.
Rank all 1,024 records and keep eight. Lower address wins ties.
Also test retrieval coverage with each date alone. **Current**
is the all-G5 bank with G5 keys. **Literal** uses Lexical and
the original stored subwords in place of decoded text. This
reference pays the actual cost of retaining exact text. These
are exhaustive scans. There is no tree or speed claim.

Record top-eight eligibility, selection, and true address plus
perfect recovery of all 64 subwords. Count which dates win and
acceptances of wrong or absent matches. Shift addresses one place
within each bank as a damaged retrieval check. For each age
also read the correct address and the next address as a wrong
control. Keep all decoded records, including faulty ones.

## Read before predicting

Use F258 to predict all 32 observed subwords from each candidate.
Select the cheapest candidate, breaking ties by earlier rank.
Keep F430's 5% setting without recalibration using the gap in
observed cost to second place. For Lexical and Literal use its
Lexical threshold. For all learned rankings use its Learned
threshold. Score F437's Soft probability mix with Recent.
Give the selected passage 75% if the gap strictly beats the
threshold, 6.25% otherwise. Update both weights only after each
true answer is revealed. Reset between questions. Record net
gain, harm frequency, and the largest excess cost per question.
Direct address and wrong address use the supplied text without
a gate. Charge both prediction views whenever mixing.

Cache identical candidate reads only when the visible question
and all 64 decoded IDs are the same. Report logical work and
actual numbers of unique prices. Check cached against uncached
scores under reordering, compare with F437's saved controls
and verify that no future word affects candidate selection.

## Stop on invalid inputs

Require full G5 checkpoints on all paths, F442 replay and the
F437 panel including immutable G0 and G1 bytes on their original
positions. Confirm F437's existing G2 decoding and F258 Recent
prices, known addresses and displaced controls. Verify balanced
date assignments, frozen snapshots, independent query projections,
causal predictions, cache checks, posting identity, ties and the
original numerical gates. Check every bank on each path at G5.
Require at least 85% exact G5 reads, at least 10% Current learned
coverage and 40% Lexical coverage. Displaced controls must fall
below 5%. Supplying the correct G5 address must save at least
0.10 bits versus Recent and 0.20 over a wrong one. These are
F437's floors on the positive path. Old-date failures are outcomes.
Stop if a prerequisite fails.

## Separate decisions for Bookends

Use the registered primary path of F442 regardless of its outcome.
Report the other three controls even if these tests fail. Resample
1,536 paired questions within bank 5,000 times, seed 4571. Keep
all six assignments and missing conditions together. Use 95%
percentile intervals conditional on these fixed models and banks.

* **Search.** For G0, Refresh must gain at least ten percentage
  points over Saved in the share of queries selecting and exactly
  reading the target, with a positive lower bound. Also require
  Refresh top-eight G0 coverage within two points of Current
  including the paired lower bound. F425 recovered about 23
  points of eligibility, with a gap below one point to fresh.
* **Use.** For Lexical require positive savings over Recent and
  at least 90% of Literal's gains with the source, for every
  writing date. Missing cost must stay within 0.005 bits per
  subword of Recent. Require all three including adverse interval
  endpoints as in F436. Require Literal's present point gain
  above 0.10 so the retention criterion is informative.

A point miss is negative and a bound miss alone inconclusive.
Report each condition and compare the two frozen indexes against
Refresh. Archive rows, packets, keys, lists, prices, gates and
measurements. Verify arrays and results in a fresh process. Audit
assignments, ranks, selection, exact reads, probabilities, controls,
intervals and verdicts separately on CPU. Allow 25 minutes per
stage and a 110-minute total window including waiting for F442.
