# F241 · Does a four-path search still work after the reader learns?

[Recent training](../00238-recent-tune/README.md)
· [Search](../00236-forest-paths/README.md)
· [Displaced paths](../00239-path-fidelity/README.md)
· [Dense controls](../00231-fold-tune/README.md)

## Decision before scoring

F236 recovered many distant names by selectively reopening
individual entries in the last layer. Its 32-path comparison
was primary. Here register **four paths per head** as primary
and test whether they work after ordinary Recent training.

At 5,000 updates require the following on **each** start.

1. On scattered far names, Key4 improves paired wins by at least
   five percentage points over **each** of Base and Shift4, with
   a strictly positive lower 95% bound for each gain. Require a
   smaller mean matching-name cost than both. The gain floor
   follows F236.
2. On each placement and gap, Key4 wins at least 80% as many
   pairs as the stronger of the initial and continued Dense
   controls, with positive median spelling influence. This is
   F238's absolute recall requirement.
3. On each medium cell Key4 loses less than five percentage
   points against the corresponding Base, at most six net
   pairs out of 128. This follows F233's medium safeguard.

Report each part separately. Missing any part after qualification
is negative for the joint decision. No rescue by Key16, Full
or a different checkpoint. This is an inference intervention
on stories held out of training and reused in development. Repeated
use limits generalization claims. No training or closed exam.

## Identical prompts and reader states

Use both F238 Recent starts, 1461 and 1462, at exactly 0 and
5,000 updates. Step 0 loads the original F157 Dense weights.
The endpoint loads F238's own trained weights. Require verified
F238 before admission and pin its setup, result, fit manifests
and terminal checkpoint hashes. Use FP32 on one RTX 4090.

Retain all [F227](../00227-fold-placement/README.md) shifted
and [F228](../00228-fold-scatter/README.md) scattered stories,
128 medium and 128 far on each placement. Medium has 256–511
intervening bytes, far has 640 or more. Reconstruct the identical
8,192-byte inputs, four variants per story. For each first
spelling compare both complete answer spellings by summing
their causal log probabilities. Require strict preference for
both matching spellings to win a pair.

* Apply Recent in layers one through three on every position.
  Share these states and the resulting last-layer keys and
  values among all reads at this checkpoint. Use only the
  queries that predict answer bytes. No search gets an earlier
  address or a future byte.
* **Base** reads Recent in layer four without searching.
  **Key4** and **Key16** rank pooled keys by the query dot
  product. Open both children and keep the weaker sibling
  in the cover while descending toward the stronger child.
  Use F236's tie handling and log counts in the final softmax.
* **Shift4** applies F239's displacement of each of the four
  starting choices by half its local node, retaining widths
  and following the same rule. Require matched split counts
  and key scores per head and query.
* **Full** reads every exact key in layer four over those same
  Recent states. It is a diagnostic upper budget. Reading
  every key at every position would be quadratic. F231's two
  all-layer Dense checkpoints provide separate quality targets.

## Admission, measurements and verification

Before the main comparison check all [admission limits](00229-path-adapt.json).
Check that both Dense controls win at least 80 pairs with positive
median effects in every cell. Use F228's eight separate pilots at
all four model states. Require Base and Full to reproduce the
corresponding native layers' full-name costs. Verify complete
disjoint coverage by direct FP64 recomputation at the first
answer query of each pilot. Check Shift4's matching cost. Score
again with the unseen suffix masked at each answer query while
keeping the original labels. Alter the last visible byte as a
sensitivity control. Test scoring and thresholds synthetically.

At evaluation require Base and Full to reproduce F238's native
and full-last-layer controls on both placements, including all
paired decisions and full-name scores within 0.001 bits.
Compare frozen scattered far counts with F236 for context.
Recompute all scores in a fresh process with independent CPU
FP64 reductions within 1e−6 bits. Recount decisions and costs
independently. Stop as inconclusive for failed checks,
nonfinite values, missing evidence, or a command exceeding
ten minutes.

Report paired counts, matching and swapped costs, median half
shift in spelling log odds, gains and losses, and the Full
endpoint. Count live and padded key scores per answer query
and head, including discarded parents when searched. These
counts do not establish runtime. Use 5,000 paired whole-story
draws per cell with NumPy seed 241, stratified by first name
page on scattered prompts. Share draws across starts, readers
and checkpoints within each cell. Give 95% percentile intervals
for win changes and matching-cost differences. Also estimate
whether the search benefit fades by comparing Key4 minus Base
after adaptation to that same gap before it, with a paired
difference-of-differences interval. Keep the size and direction
of this descriptive change separate from the primary decision.
