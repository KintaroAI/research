# 00013 · Can a local branch reject a misleading neighborhood?

**Date** 2026-12-27

Combine [c/00021](../00021-wall-credit/README.md)'s one-bit feedback with the shared
drive control from [ts-00033](../../thalamus-sorter/README.md) and an order-sensitive
branch. A good branch should keep a useful neighbor and refuse a misleading one when
the global rhythm is removed.

## One intervention

The first two nonblank cues have order AB or BA, with variable blank gaps and endings
that leave identical recent observations. Each distinct order recruits a private
receiver and sender, with no supplied world number. The order key is designed.
One branch predicts AND of two nearby bits and the other predicts NAND of a
different pair. Repeat with the parents of BA hidden. Nine visible cells plus the
hidden pair share a fresh low or high activity rate of 1/8 or 7/8 on each trial,
independent conditional on that rate. At test remove the rhythm completely.

Test every pair of visible cells. Each sends one four-valued symbol to its own fresh
receiver and gets one correctness bit back per prediction. Fit on 512 scenes, rank
on 128 unseen scenes and test the chosen pair on a further 128, without further
learning. Use identical scenes across candidates. Explicitly count the parallel
messages. No comparisons using deployment scores for model selection.

Compare commitment when beating a fitted constant by at least four validation wins
with also requiring four wins over a predictor fitted to the majority bit of the
remaining seven cells. If rejected, use the fitted constant. Report all ties and
resolve deterministically. Apply the same threshold to both rules. No tuning.

## Decision

Use two seeds and both orders of training. With learning off, exhaust all 512 visible
rows and four hidden pairs. Test the first branch before and after training the other.
Require exact selection and perfect prediction when the parents are visible,
refusal and 75% when hidden, and no loss on the first skill. Compare a cue swap on
identical observations and shuffled reward assignment. Disclose how much context
was engineered, the lack of a discovery claim, and all negative controls. Include a
standalone interactive display with adjustable cues, bits and results.
