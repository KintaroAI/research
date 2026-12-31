# F486 · How much did immediate continuity help?

[F476](../00476-subword-tagtest/README.md) found that with eight
rare IDs the reader picked the true address every time it made
the eight candidates. [F483](../00483-subword-silence/README.md)
gave that winner less influence when evidence was weak. Both
observed the **very next** 32 subwords after the stored 64.
Do the same address, reranking rule and trust threshold work
after an interruption? Separate exclusion from the list, choice
among the eight, permission to use a winner and actual benefit
from a known address.

## Reserve two independent panels

Use open TinyStories shard data38 for the first panel, data37
for confirmation. Earlier selection programs scanned these files.
Exclude every document chosen in F228, F235, F242, F325 including
filler, and F329. Check hashes from the archived sources and rows.
Also exclude canonical duplicates against all remaining **open**
shards, in particular all of F146's training and validation files,
all of data49 including the F476 suffix and the other studies'
data40 through data48. Deduplicate within and between the two
chosen shards, giving the first priority. Casefold and normalize
whitespace. Exclude empty stories. Keep data01 and the closed
exam sealed. An earlier scan can overlap this material, a chosen
document for the named studies cannot.

Encode stripped stories separately with the F257 tokenizer. Require
exact text and byte round trips. With generator seeds 4861 and 4862,
choose one uniform 224-ID window per story of sufficient length
in input order. Use the same source and three observed spans.

| Hidden IDs | Source | Observed | Predict |
| --- | --- | --- | --- |
| 0 | 0–63 | 64–95 | 96–127 |
| 32 | 0–63 | 96–127 | 128–159 |
| 96 | 0–63 | 160–191 | 192–223 |

Offset 96–127 is a future for the first condition and visible in
the second. Evaluate them independently, with no shared state,
learning, adaptive cutoffs or access to the other conditions.
Screen **all three** before sampling. Drop a story if any observed
span shares any four-ID sequence with its own source. Shifting the
gap changes the observed and predicted words as well as distance.
Report separate Recent controls. A change in gain alone cannot
isolate distance as the cause.

Permute passing windows and candidate distractors using the
same generator per panel. Reserve up to 4,096 windows and
1,536 distractors from the first 64 IDs of stories of length
64 through 127. Discard exact matches against the F257 training
stream for any 64-ID source or any of the five contiguous
32-ID chunks following the source. In draw order retain 3,072
windows and 1,024 distractors per panel. Skip duplicate sources
or observations, including within one window, or any common
16-ID sequence between any observation and any source in
either panel. Require no repeated observation from F476.
Stop on insufficient eligible stories. Commit to both panels
and all thresholds before scoring. Report counts and exclusions.

Use four 1,024-record banks per panel with 768 targets and 256
distractors. Permute addresses with seeds 4863 and 4864. Follow
F476's single mixed assignment. Assign G0 through G5 in cycles
in target order, then separately in ascending distractor address
order. All three conditions retain each root, decoded IDs and
address. Pair banks 0 and 1, 2 and 3 for missing. Keep F442
Bookends writers, G5 reader, F258 predictor, Rare8 address,
F471 frozen training frequencies and F476 tie rules. No
training or new calibrations. No target labels in retrieval.

## Separate the four possible failures

1. **Find.** Offer the same eight highest Rare8 scores among
   1,024. Count true offers and one-place displaced hits.
2. **Choose.** Give the top position to the passage predicting
   the observed span most cheaply. Prefer earlier rank on a tie.
   Report both unconditional hits and conditional accuracy when
   offered. For a diagnostic called Inject, force the real source
   into the eighth slot if missed and leave already correct lists
   unchanged. Rerank those lists with exactly the same rule. This
   measures selection with the right address always available.
   Never use Inject in natural or missing searches.
3. **Use.** Freeze F483 Soft and Selective, including both exact
   cutoffs. Start Soft at 75% retrieved weight if the lead over
   second strictly exceeds 24.3860 bits in full precision. Else
   give it 6.25%. Selective uses 75% only above 37.2937 bits,
   else zero. Update weights causally after each realized future
   wordpiece. Count high permissions on wrong addresses, harms,
   excess bits, worst case and logical positions for each policy
   across present, missing and Inject.
4. **Read.** Bypass search and supply the correct G5 reading
   directly. Compare against Recent and the one-place displaced
   reading with both unblended prediction and a fixed 75% initial
   weight updated causally as above. Also measure unblended
   literal text at the supplied address. These are interventions
   with access to the answer address. No hidden text or gap token
   fills the interruption. Report predictions without filtering
   by eventual success.

## Qualification

Stop if F476 hashes, F483 calibration from F471, old observed
costs, held eligibility, assignments or reference gains cannot
be reproduced. Recreate at least the F476 Rare8 present and
missing rankings, choices and Soft and Selective outcomes from
the frozen prices. Reprice a sample of both conditions with
the actual model. Require the 1,969 F476 offers and selections
and its counts of 201 and 31 high missing permissions. Test
score causality, shuffled order, exact cutoffs, full ties,
injection with and without a hit, no double insertion, age
assignments, separation of questions, missing retrieval across
banks and the two-bit per-sequence bound for causal mixtures.

On each bank of both new panels require G5 exact reads of at
least 85% of all and eligible records and at least 80% in each
of the six target dates. For gap zero require above 40% top-eight
coverage, below 5% displaced coverage, and unblended direct gains
at least 0.10 over Recent and 0.20 over Wrong. Verify correct and
displaced address arithmetic separately at every gap. Treat poor
gapped results and any drop in ranking or reranking as findings.

## Decisions

Use 5,000 paired percentile draws **within each bank**, with
seeds 4865 and 4866 for the two panels. Keep each window's three
observations, both availability conditions and every intervention
together. Use individual 95% intervals. Judge 32 and 96 separately.

* **Choice loss.** Require Inject selection accuracy strictly
  below gap zero. Also report the changes in natural coverage
  and conditional selection separately.
* **Supplied utility.** With 75% initial weight require positive
  direct-address savings against both Recent and its matched
  displaced control. Report when unblended savings disagree.
* **Retrieved utility.** Judge Soft and Selective separately.
  Require positive present savings against Recent and a positive
  present minus missing difference. Require missing mean loss
  within 0.002 bits per subword of Recent. For Selective also
  require at most 3% high missing permissions and at most 3%
  missing questions harmed. Harm uses F483's excess above
  1e-10 bits over all 32 subwords.

Require point and adverse endpoint in each panel. A point miss
is negative, an interval-only miss inconclusive. Require success
on both panels to claim replication. Report individual panels
even if they disagree. These are same-domain open studies with
one trained path. The tests do not measure generated histories.

Save panel coordinates, exclusion evidence, addresses, candidate
lists, costs and paired outcomes. Reproduce in a fresh process
and audit independently on CPU. Include cache work, admission
checks and limitations. Allow 25 minutes per phase and 80 total.
