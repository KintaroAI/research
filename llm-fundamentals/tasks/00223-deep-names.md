# F235 · Can a summary carry a name beyond every direct read?

**29 December 2026** · [F228](../00228-fold-scatter/README.md)
· [F234](../00234-forest-window/README.md)
· [F158](../00158-normalized-name/README.md)

## Question and decision

Can Recent win at least 80% as many paired choices as Dense
with positive median spelling influence on **both** frozen F157
starts when the whole earlier spelling lies outside the window?
Use the original F157 Dense weights, starts 1461 and 1462,
in FP32 at 8,192-byte capacity on one RTX 3090. Use the four
readers from F234, full Dense, Recent, Window and Fold128.
Recent, Window and Fold128 receive the same total number of
legal attention scores. Use no privileged locations. No training,
closed exam, prompt replacement or retries based on model scores.

The registered primary decision concerns the ratio of total
wins. Report separately whether Recent beats Window. Require
the lower 95% paired bound on that difference to be positive
on both starts to claim a gain from the Recent policy over a
same-budget exact window. A miss on a qualified primary test
is negative. A failed prerequisite or audit is inconclusive.
Even when direct access is impossible, earlier layers can
forward information through intermediate tokens.

## New open cases

Scan TinyStories data25 through data48 in numeric shard order,
then source order. Exclude canonical documents from every shard
in F157's F146 manifest, plus all of data01 and data24 including
the older name tests. Exclude F158 and F228 report and pilot
masked templates. Keep one candidate per unique story with
unique masked prefix using the original F158 eligibility rules,
longest eligible gap and stable tie order. Require at least
1,281 bytes between the first two occurrences and the end of
the second spelling within the first 2,048 original bytes.

Stop at 136 qualifying stories. Use the first 128 for measurement
and the next eight for pilots. If the full scan yields fewer,
use the largest multiple of 32 allowing eight separate pilots.
Stop if fewer than 64 report stories qualify. Pin opened shard
hashes, identities and packed bytes before comparison.

F146's report stream ends at 8K row 1,023. Use disjoint 8K
prefix rows numbered 320–447 in report order and 448–455 for
pilots. These avoid F217 and F228 name prefixes and the ordinary
256–287 comparison. Prefixes are open report material. Keep any
earlier distractor names. End each prefix with two newlines.

## Position and coverage

Let q be the query immediately before the second spelling.
Shuffle an equal number of copies of pages 20 through 51 with
NumPy default_rng(235). Assign the pilots pages 20, 24, 28, 32,
36, 40, 44 and 48. In report then pilot order, sample one offset
per story uniformly from 0 through min(127, gap − 1,281) inclusive.
Set q to 128 times the page plus the offset. Shift the story to
place its second spelling at q + 1. Pad after the answer to 8,192.

The first spelling ends at q − gap, strictly before ten whole
blocks preceding the query block. Verify this at every byte of
each answer, including crossings. In every layer check the
earlier name is omitted by Window and has no singleton entry
in Recent or Fold128. For the earlier prefix and all source
bytes, check the actual maps against independent membership
and multiplicity counts. Keep the causal block and one complete
previous block in the first three layers, four in the last.
With n older blocks, each policy allocates 128 × bit_length(n)
additional legal scores. Window assigns them to the most recent
keys. The two summary readers cover the entire earlier prefix.

## Admission and measurement

Rebuild every variant independently and verify all hashes,
balanced pages and case exclusions. Require a perfect oracle
and reversed control and zero paired wins for fixed bias.
Check the eight separate pilots on all readers and both starts
for causal suffix edits and independent CPU FP64 reductions.
Require Dense to win at least half of report pairs and show
at least one median bit of influence on each start. Stop
before comparing compressed readers if the [gates](00223-deep-names.json)
fail. Keep all selected stories regardless of the outcome.

For each first spelling score both entire second spellings as
sums of next-byte log probabilities. Require strict preference
for the matching name in both contexts. Report paired and
reversed counts, median half shift in log odds in bits,
matching and swapped costs, shared, gained and lost wins.
Compare each reader to Dense and Recent to Window and Fold128.
Use 5,000 shared paired story bootstrap draws within query page,
NumPy seed 235, for 95% percentile intervals on win-rate and
matching cost changes. Describe page quartiles, prior candidate
mentions and source group sizes. Replay all four readers from
fixed weights with independent FP64 score reduction within
1e−6 bits and independently recount the decision.

Save the rows, eight pilots, packed stream hashes and raw
candidate scores for all arms. Expose the same fixed report
rows with `deep_names.fixtures(out, cache)`. No rescanning
the training corpus in follow-ups.
