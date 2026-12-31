# F476 · Do eight IDs still win on different stories?

[F471](../00471-subword-tags/README.md) put sixteen rare
subwords into a small address per passage. Eight performed
better in a secondary comparison, reaching 1,030 of 1,536
passages versus 993. But absent sources drew a high initial
weight in 5.28% of eight-ID searches versus 4.58% with sixteen.
Test both differences on new stories with no tuning.

## Reserve a new open panel before scoring

F437 reused most eligible questions in the open F257 report.
Use the **unused suffix** of the same open TinyStories data49
JSON shard. Pin F146's shard hashes and F257 tokenizer. Skip
the 10,831 stories that supplied F146's report, including the
partly retained final story. Exclude all canonical story matches
from that prefix and the raw validation and training shards
listed in F146's manifest. That is conservative where F146
stopped part way into a shard. Match casefolded whitespace-
normalized text. Deduplicate within the new material as well.
Leave the reserved data01 and the closed exam untouched.
Document the source boundary, eligibility counts and exclusions.

Encode stripped stories separately with F257. Use generator seed
4761. For each eligible story of 128 or more subwords draw one
128-ID window uniformly. Store the first 64, observe the next
32 and predict the final 32. Exclude windows sharing any
four-ID sequence between source and observation. Pick 3,072
queries by a seeded permutation. Use the first 64 IDs from
1,024 shorter stories of length 64 through 127 as distractors.
Ensure no repeated source or visible question, nor a 16-ID
question fragment in any stored source. Skip conflicting items
in draw order. Stop for insufficient eligible cases.

Randomly permute 768 sources and 256 distractors into each of
four disjoint 1,024-record banks, seed 4762. Missing questions
use the paired bank, 0 with 1 and 2 with 3. Use one mixed
assignment per bank. Assign the 768 targets date i modulo six
in question order within each bank. Assign the distractors
the same cycle in ascending address order. Each date gets
128 eligible targets per bank. Encode with the six Bookends
writers from F457 and read with the final G5. The experiment
tests generalization across questions, with the writer path
and reader unchanged.

## Fixed competition and cost

Use F471's frozen counts, IDF weights and address rules. Compare
the two prespecified budgets Rare8 and Rare16. Include All with
the same frozen weights as a control. Each query searches all
1,024 addresses and offers eight. Score F258's observed text
likelihood from each candidate, resolving ties by earlier
rank. Keep the original strict F430 lexical cutoff. Apply
F437 Soft to the chosen passage and the Recent prediction
with unchanged initial weights and updates. Hold the number
of prices constant. Count cache and storage costs. No compact
address selection sees the query, address labels, writing date,
source availability or future.

Verify F471's hashes and original tag arrays, new source
exclusions, all question, bank and age counts, exact tokenizer
round trips, frozen paths and independent causal prices.
Require each bank to recover at least 85% of all and eligible
64-ID messages at a supplied address. Require at least 80%
of each bank's 128 queries per date to decode perfectly.
Require per bank All top-eight coverage above 40%, displaced
coverage below 5%, and correct-address savings at least
0.10 bits per subword over Recent and 0.20 over a displaced
address. Displace one address within its bank with wrap.
Stop on failed setup, scoring or numerical checks.

## Two independent confirmations

Use 5,000 paired percentile samples, seed 4763, resampling
questions within each of four banks with both availability
conditions attached. Use individual 95% intervals.

* **Benefit.** Require Rare8 to exceed Rare16 both in top-eight
  coverage and in bits saved per future subword with the source
  present. Report the absolute savings for all methods, exact
  recovery, high weights assigned to wrong records, and the
  paired differences in each bank.
* **Missing risk.** Require Rare8 to assign high initial weight
  to absent passages in at most 5% of queries, the original F430
  target. Allow at most one percentage point more such events
  than Rare16. Keep missing mean loss within 0.005 bits per
  subword of Recent. Count every high weight as wrong in this
  condition. Also report the frequency of net harm, mean gross
  harm and worst excess bits per sequence separately for high
  and low weights and the overall mean.

Require each condition on its point estimate and adverse endpoint.
Point misses are negative. Interval-only misses are inconclusive.
Do not retune the cutoff or budgets. Report both decisions even
if one fails. The result covers these open questions in the same
domain. It does not measure generalization to another corpus.

Save inputs, tags, prices, lists, decoded messages and decisions.
Replay the run in a fresh process. Check canonical deduplication,
IDs, rankings, selections, missing costs, intervals and decisions
separately on CPU. Allow 25 minutes per phase and a 70-minute
total window.
