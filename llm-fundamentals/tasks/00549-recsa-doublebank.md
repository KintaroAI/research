# F561 · Do the same searches work when the memory doubles?

[F555](../00555-recsa-blendlist/README.md) found that two
narrower searches together beat either full single index. Keep
the models and number of finalists fixed as each bank grows
from 49,152 to 98,304 passages. Also test whether retaining the
first 16 entries of each posting list gives older memories an
advantage.

## One append, two cohorts

Use the [F478](../00478-subword-lexbank/README.md) and
[F542](../00542-recsa-calibration/README.md) open banks in their
published storage order. Append F542 after F478 separately
within each bank. Keep stable addresses and all 6,144 questions.
Evaluate after the append. Earlier and later are simulated
arrival order. Both panels have already been studied. The closed
exam stays sealed. Use no training or retrospective tuning.

Each record stores 128 subwords. Omit 96, observe 96 and
forecast 32, revealing each target after prediction. Supply the
resumption time. Test each question against each bank. One bank
contains its earlier passage and the other lacks it. Other
records also differ. No source flags, address labels, panel,
future or answer statistics may enter scoring. Report the
earlier and later cohorts separately and pooled.

## Keep one 16-way comparison and two readings

Use F555's content pages, joining both histories under the next
tree level. Keep the same folded keys and 128-component summaries.
The full beam 64 now takes 1,278 internal and 192 leaf scores.
Beam 29 takes 642 internal and 87 leaf scores. Use the original
F542 lexical rules over the merged bank. Pick up to 16 rare
clues for full and eight for half, keeping 16 addresses per
clue. Preserve exact lexical scoring of the reached records,
earliest-address fallback, full-bank frequencies and stable
smaller-ID ties.

Use F548 Found at step 3,072 with training normalization on 16
distinct candidates. Choose two for F546 Shared. All mixed lists
alternate by rank, tree first, skipping duplicate addresses.
Preserve nominee order for final ties.

* **Even**, **RareKeys** and **Wide** use the full tree, the full
  lexical search and the two full lists together.
* **Tree**, **Lex** and **Mix** use the two half searches alone
  and together. As damage, **Shift** rotates the half lexical
  list by 1,536 within each cohort before alternation, scoring
  with the actual question. **Exact** replaces Found on Mix
  with FP64 cosine.
* **Reverse** is Mix holding the latest 16 addresses per clue.
  Reverse only posting admission. The tree, addresses, ties,
  frequencies, search limits and query order stay unchanged.
* **Sample** is Mix using a uniform reservoir per clue. Assign
  one random unsigned 64-bit priority per record, shared across
  its clues, seed [5611, bank]. Keep the 16 lowest priorities
  per clue. Assert priorities are unique. Each list is a uniform
  sample. Lists can be correlated. No source signal. Count the
  extra priority storage and replacements.

Measure actual postings, lexical record and event scans, overlap
of choices and membership before and after the cap, fallback,
updates, per-index storage and comparisons. Count each kind of
work separately. For a mixed policy both indexes must be present.
Charge changing record scans even at identical posting budgets.
Report the alternatives a single search could omit. This study
makes no timing claim.

## Primary decision at double size

Pool both cohorts with equal weight. Compare Mix to **both** full
singles. Require at least 120 additional sources in 16, 60 among
two, .0015 extra bits saved per present subword and .00075 balanced
over present and missing, with positive lower bounds on all four
differences. Allow at most .001 missing deterioration with lower
bound above −.002 and at most two percentage points more missing
trials harmed relative to Recent. Also require positive balanced
lower bounds over Tree, Lex and Shift. Use the same test separately
on each cohort with half the count requirements. Report loss of
savings versus F555 Mix on the later cohort at the original size.
Wide and Exact are diagnostic.

Use 5,000 paired whole-stream resamples, stratifying by four
origin shards, 12 chronological groups of 128 per shard, seed
5612. Reuse draws across both bank trials, readers, support and
policies. Use 95% percentile intervals. Negative decisions
indicate a missed point condition. Bound-only misses are
inconclusive.

## Separate tests of age bias and uniform sampling

Pair every question under both posting orders. Compare the order
that favors its cohort with the one that disfavors it. For earlier
questions this is Mix minus Reverse and for later it is Reverse
minus Mix. This alignment is for analysis only. A material effect
needs a one percentage point advantage among two and .0005 more
balanced savings with positive lower bounds. Also report which
source addresses were reachable by any of the eight chosen clues
before and after the cap. A weak aggregate effect need not exclude
a real loss on clipped lists.

If the age effect passes, require Sample to recover at least
one third of that disadvantage for both pair hits and balanced
savings, with positive lower bounds over the disadvantaged
condition. Require Sample's aggregate balanced cost to increase
by at most .001 versus Mix with lower bound on savings above
−.002. If the age effect fails, report Sample descriptively.

## Qualification

Pin prior data, cohort ordering, scorer and reader. Check
document separation, unique supported records, each missing
twin and training and validation overlap. Screen all stored
records for copies of visible questions or complete 32-ID
answers from the new queries. Block on any such duplicate.
Report earlier uses of the open panels and limits to independence.
Recover full F555 search anchors and both F553 and F551 ranks
and actual Shared prices on at least 64 cases each across banks.
Require at least .02 supplied-source savings and lower savings
after rotation on the separate F542 pilots. Check mutated futures,
both arrival orders, saturation, reservoir contents, stable
identities and decision boundaries. Stop on failed controls.
Repeat in a fresh process and audit rankings, work, forecast
probabilities and paired decisions on CPU.
