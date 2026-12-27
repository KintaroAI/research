# Task 00005 · Can a slow, irrelevant channel win by staying quiet?

**Date** 2026-12-27

**Status** Complete. See the [results](../00031-slow-decoys/README.md).

**Experiment** [ts-00031](../00031-slow-decoys/README.md)

## Question

[ts-00030](../00030-unknown-timing/README.md) counted occasions when two channels both
changed or both stayed put. A rarely changing result might attract unrelated, slowly varying
senders. Does subtracting the matches expected from the two individual change rates help?

## Matched stress test

CPU only, seeds 31001 and 31002. For each seed independently permute 64 sender addresses.
A hidden ring of 32 senders drives 32 receivers from adjacent pairs. Shuffle the receiver
addresses separately. The other 32 channels are unrelated distractors. Their identity and
their number, the coordinates, the regimes and the rule are hidden from the learner.

Use 512 training rows and freeze the chosen senders and learned table before 1,024 fresh
test rows. Test inputs, including the distractors, are independent fair bits. The same tests
apply to both versions of the training history.

- The primary stress is sparse AND. All inputs light independently with probability 1/4
  before we slow any channels. Each receiver lights only when both parents do.
- The transfer check is changing XOR. Use the balanced timing generator from ts-00030 at
  a nominal mean length of 16, with hidden sparse and dense regimes. Each input lights
  independently with probability 1/4 or 3/4 conditional on the regime.
- Include a negative version of each rule. Generate the receiver histories using an
  independent, invisible second ring under the same regime sequence. These receivers
  have the same output law but no observed parents. Test their predictions against
  fresh independent hidden inputs. AND's constant-zero baseline is 75%, XOR's is 50%.

In each world compare ordinary distractors with a matched slow version. For every
distractor, arrange its ones in one contiguous circular arc with a random starting offset
within each uninterrupted regime. Sparse AND has one regime. This changes only the order
of the distractor samples within regimes. Preserve the exact marginal counts, real senders,
outputs and test rows. A regime tends to make multiple distractors change together.
This is a controlled batch manipulation, with no use of held-out data.

## Methods and decision

All methods score each of 64 visible senders separately. Each receiver retains eight and
tries all 28 unordered pairs. Reuse the four-entry majority table, training-error contest
and tie breaks of ts-00029.

1. Compare levels with absolute Pearson correlation over all training rows.
2. Reuse ts-00030's one-step agreement, the fraction of matching flip flags.
3. Change only the score to **signed Pearson correlation between the two sequences of
   flip flags**. A constant flag sequence gives zero. This centers and normalizes for
   the two marginal rates. A positive score requires more joint changes than expected.

Check that the two training variants differ only at distractor addresses and preserve
each regime's exact counts. Stop on a mismatch. Require held-out predictions on independent
AND to stay at or below 77%, and on independent XOR within 48–52%. Every method always
selects a pair, so track how many of the eight shortlisted channels are decoys even when
no connection is meaningful.

On each seed require at least 28/32 exact pairs for raw agreement in ordinary sparse AND
and at most 8/32 after slowing the distractors to call the confound demonstrated.
Pursue the correction if it gets at least 28/32 exact pairs and 95% held-out bit accuracy
in sparse AND with slow distractors, gains at least 16 pairs over raw agreement there,
and preserves changing XOR with slow distractors to within four pairs of raw agreement
while reaching at least 28 exact pairs and 90% held-out accuracy. Require the controls,
confound and correction criteria on both seeds. Report all outcomes including any failure.
No threshold is tuned on the held-out rows.
