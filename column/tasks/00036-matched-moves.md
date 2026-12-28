# 00036 · Match the number of each move and change the order

**27 December 2026** · [C45](../00045-matched-moves/README.md) · [C44](../00044-variable-count/README.md)

C44 recovered 382/384 frozen counts. Even ignoring order a fixed rule
with hindsight could recover 338 from move totals. Can the frozen parser
separate unfamiliar sequences when both A and B totals agree exactly?

## Coverage first

Use the open C44 archive, seeds 0 and 1, CPU. At length 14 compare five
and six groups. At length 15 compare six and seven. Enumerate all strings
of the original four spellings in each case. Verify unique expansions.
Within each seed exclude every string in that seed's C44 training trials
or evaluation probes. No cross-seed sharing of learner state. Report
coverage before scoring, including the number left on each side for
each shared (length, B count) and the maximum disjoint pair count.
Keep every cell with both sides represented. Report unsupported cells.
Do not relax matching to fill any gaps.

Score each eligible raw string once per seed and arm. Compare all
cross-pairs within a cell by taking the product of its two sides.
These pairs reuse strings and do not count as independent trials.
Average members equally within each side, sides equally per cell, cells
equally per length, lengths equally per seed, seeds equally overall.
Report unique string results as well. As a stricter diagnostic, also
check which cross-pairs agree on the counts of AA, AB, BA and BB among
overlapping adjacent moves and report both-correct counts on those pairs.

## Frozen test

Keep C44's final 1,278-trial snapshots, learned operations, maps and
test tiles. Present strings independently, sorted by raw A/B spelling
within a seed. Use C44's count_parser.choose with draws from
Random(4520+seed) in that order, two draws per string shared across
arms. Discard all prospective updates. Infer sees just the complete
raw string. Blind uses C44's uniform count then uniform split. Known
receives the true count only, with its own frozen weights. No arm sees
the partner, correct cuts, original dictionary, cue, task outcomes or
matching metadata during parsing. Keep all three counts available even
when the evaluation compares just two.

For each string use the C44 test tile indexed by its zero-based position
modulo 192. After choosing, give every cue and every valid start index
for that cue's width in the original sequence. Apply the arm's learned
operation inside its own parse. Score the final button as in C44, with
a missing interval scored wrong. Also score Blind's same splits with
Infer's winners as a diagnostic to isolate grouping from operation errors.
Report exact splits, interior cut matches, retained spans, missing spans
and accuracy on substitutions. No training or parameter selection.

## Decision and stop

For each seed and length require Infer to exceed both Blind and 50%
balanced member count accuracy. A fixed rule using only the two move
totals can get at most half right. Also require more than half of
cross-pairs to have both counts right and a lead over Blind. The half
threshold matches random assignment even if told the two counts to
distribute. Require a strict lead over Blind for both splits exact, and
over Blind with Infer's winners for substitution accuracy in each seed
and length. Report gaps to Known. Ties, missing lengths or mixed seeds
leave the corresponding claim inconclusive. Report sparse support and
the stronger adjacent-move match separately. Stop on source drift,
exposure to evaluation labels, changed state, mismatched inputs or
disagreement with independent enumeration. Stop after these open tests.
No new training, tuning or closed exam.
