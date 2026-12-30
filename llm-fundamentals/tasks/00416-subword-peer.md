# F428 · Can one reader use another language model's summary?

[F418](../00418-subword-bridge/README.md) found that the mean
of 15 of the reader's input embeddings plus the last literal
ID beat two compressed tree vectors. In the provisional
[F424](../00424-subword-anchor/README.md) results, changing the
averaged table to Split hurt accuracy while permuting the original
coordinates had little effect. A language modeling objective might
explain more than sharing an exact table. Test transfer to a newly
trained second reader.

## Match the language training

Use frozen [F258](../00258-subword-dense/README.md) as A. Train B
from scratch on the same F257 TinyStories data and schedule,
changing only the initialization seed from 2581 to 4281. Use
F258's training function, 48,421 updates, 1,024 positions, eight
rows per batch. Verify the archived batch order and rates.
Retain the original finite checks every 100 steps and validation
stops. Compare the terminal models only. Freeze B thereafter.

Before training, require exact F418 and F424 identities and Pool
replay, unchanged schedule, non-identical model starts, tied
output, changed weights after a disposable B update, causal
readout and analytic logit costs. Retain F418 panel and eligibility
floors. After training, before fitting any adapters, require
absolute A/B differences strictly below .05 bits per subword on
F258's 262,144 open text predictions and each of F418's Full and
Tail immediate report costs. This allows less than a quarter
of the provisional .21 WR penalty for reader quality differences.
Require B Full to beat an exchanged prefix on the original 512
pilot stories by at least .02 bits. Check frozen state, literal
alignment, first forecast isolation, nonzero gradients and a
disposable adapter update at each new pairing. Stop downstream
work on any failed qualification. No restart or selection.

## Separate message, interface and recipient

Use F418's exact adapter, initialization, objective, exposure,
4,096 update schedule and scoring. Keep all 8,192 report stories
and the same exchanges, strict no-shared-ID and delayed screens.
For a pooled message XY average the first 15 subword embeddings
using table X. Supply the last ID separately and look up its
embedding using Y. Adapt these two slots jointly into two positions
for recipient Y. Use F424's per-slot RMS matching to Y's own
pool over the first 4,096 training examples before FP16 rounding.

* Use AA from F418. Train AB, BA and BB. Also use the F354 Split
  writer input table W, with WA from F424 WR and a new WB.
* Test the learned Split tree directly on B. Fit SplitB with the
  original two vectors as in F418. Fit TreeB with F424's one
  averaged summary of overlapping leaves plus B's literal.
  Compare to SplitA and TreeA from F418 and F424. Require
  successful readback before averaging on both sources.
* Without fitting, feed BA inputs to the AA adapter and AB
  inputs to the BB adapter. Each time keep the original listener,
  literal and adapter. Only the table that produced the summary
  changes. This tests what survives without learning the interface.

Six new adapters. Frozen model parameters never receive gradients
during the adapter stage. Stop on nonfinite training, time limit
or failed verification. Verify qualification before spending
more time if any input, code or weights change.

## Pass rule

A summary from the other language model must cost no more than
.02 bits extra per immediate target versus the recipient's own,
with the paired upper 95% bound below .02. Require at least
.02 bits saved over the W-table alternative and over exchanging
with messages ending in the same two IDs, with both lower bounds
positive. Require a positive lower bound for that exchange on
targets in neither source. Pass in both directions. A point
miss is negative, a bound-only miss inconclusive. Score the
frozen adapter swaps on the same criteria separately.

Margins use F418's smallest useful gain. Draw 5,000 paired
resamples in F418 order by story or whole ending group. Report
all directions, including Split and the strict and delayed
subsets. This is one pair of language models with a shared
tokenizer, word order, architecture and domain. No zero-shot
cross-language claim. Keep the closed exam sealed. Replay
terminal predictions and adapter outputs in a new process.
Check schedules, selected logits, scoring, intervals and decisions
with a separate CPU audit.
