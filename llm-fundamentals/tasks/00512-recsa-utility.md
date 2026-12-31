# F524 · Teach a reader which memories help prediction

[F386](../00386-subword-confirm/README.md) selected the more plausible of
two retrieved passages and trained a rule for accepting a correct
source. [F391](../00391-subword-hedge/README.md) kept both the recent
and the selected prediction available. Its Soft rule saved .018757
bits per future subword with the source and .002437 without it. Can we
learn how much to trust each candidate from its effect on prediction?

## Same evidence, different targets

Use [F370](../00370-subword-offset/README.md)'s frozen Random retriever
and [F258](../00258-subword-dense/README.md)'s frozen reader. Keep the
first two width-64 tree candidates. A trial stores 64 subwords, omits
96, shows 96 and predicts the next 32 with earlier true answers
available. Each trial is scored with and without the true passage
in banks of 24,576. Fit on [F376](../00376-subword-width/README.md)'s
3,840 stories, test on F386's separate 3,840 stories. Also test
unchanged on [F478](../00478-subword-lexbank/README.md)'s 3,072
RareKeys questions with 49,152 records, pricing the final 64 and
reading the full 128. These are reused open probes. No closed exam.

Give separate copies of the same scorer the same 7,680 training
rows. For each candidate, provide 16-subword blocks of observed
prediction costs, differences from the other candidate and from
recent text on the final 64, and key cosine. One shared attention
layer pools this evidence into a score per candidate. Give Recent
logit zero. Mix 75% of this three-way softmax with 25% Recent.
This protects at least one quarter of the recent prediction on the
whole continuation. Seed 5241, width 16, two heads, no dropout,
600 AdamW updates of 128 shuffled examples, rate .003 decaying
to .0003 by cosine, decay .01 and clip norm one. Use terminal
weights. Only the training objective changes.

* **Identity** minimizes log loss for the correct candidate or Recent
  when neither is correct.
* **Utility** minimizes the log loss of the entire 32-subword
  continuation marginalized over the three views. It gets no source
  labels. No continuation costs enter either scorer as features.

At test time freeze initial weights before reading outcomes. Predict
each next subword with the current mixture. Multiply view weights by
each observed probability only after issuing that prediction, then
normalize. Reset on every trial. Compare with Recent alone, F391 Soft,
equal thirds and Utility with both candidate weights exchanged.
Also concentrate Utility's initial older mass on its stronger candidate
to measure how much benefit requires two continuation reads.
Report reader positions. Do not claim a speedup.

## Qualification and verification

Bind all archives, verify canonical document separation across the
three panels and F370, and test for duplicated records and queries
between fit and test. Verify paired support, both candidate prices
on sample prefixes, frozen reader scores against the earlier winner,
and the existing Soft results. Require at least .02 bits available
from a supplied source on each panel and 100 examples in each source
class on the fit panel. Test suffix damage, candidate permutation,
loss arithmetic, equal initialization, gradients and a matched first
step. Stop on a failed control, insufficient support or nonfinite
values. Use one RTX 4090 for frozen reads and CPU for the new scorer.
Archive training traces and parameters. Replay both fits, reads and
scores, then independently check the score arithmetic on CPU.

## Decision

Use the F386 panel for the primary decision. Require Utility to
save at least .001 bits per predicted subword over Soft on present
trials, improve the equally weighted average of present and missing
trials over Soft and Equal, and cost less than .005 extra bits
against Recent when missing. The .001 is about 5% of Soft's earlier
gain. Separately test whether Utility beats Identity on the same
balanced score. Require positive lower 95% bounds for improvements
and an upper bound below the missing limit. A point miss is negative.
Uncertainty alone is inconclusive. Use 5,000 paired percentile
bootstrap draws by story, seed 5242, keeping both banks together.
Repeat descriptively on F478 with balanced resampling by shard.

Report first-target and full-horizon costs, source coverage, correct
initial candidate preference, harm and the cost on targets outside
the 404 F441 capitalized IDs. The scorer never sees a token ID,
spelling, absolute address, support flag, alternate trial or story ID.
The task tests reranking the retrieved pair and deciding how to use
it. It cannot repair shortlist misses.
