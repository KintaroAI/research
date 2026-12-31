# F551 · When does reranking translate into better predictions?

[F548](../00548-recsa-admitted/README.md) recovered more useful
addresses after correcting the training examples. Do those changes
improve predictions? [F524](../00524-recsa-utility/README.md) saw
an address-trained rule predict less well than a continuation-trained
rule. An exact hit can be irrelevant for the upcoming words.

## Hold the proposals and readers fixed

Use the open F478 questions and both banks exactly as in F545.
Use its 16 highest-priority proposals from each of the width-64
Fold tree and Rare. Keep query order fixed. The two searches use
different work. Within each selector compare the following.

* **Original** uses the unchanged first two of Sum or RareKeys.
* **Exact** orders the same 16 by FP64 cosine as in F548.
* **Found** uses the best validation checkpoint of FoundCombine
  in F548. It learned from training examples where retrieval could
  actually find the source.
* **Forced** uses the matched ForcedCombine checkpoint from F548.
  No positive is added during evaluation for either method.
* **Words** uses the corresponding FoundWords checkpoint.

For each pair score F546 Shared and F544 Pointer with the original
frozen weights and gate inputs. Shared sees the 96 visible IDs
after each of the two 128-ID records and uses their earlier
forecast costs to assign an initial prior for predicting 32
future subwords. Recent is the third option. Each true word
becomes visible after scoring and can affect later predictions.
Pointer uses only the recent view plus direct attention to the
two passages. Neither reader sees the search method or the
reranking scores. No future IDs inform candidate selection.
Compute both views of each story even when the real source is
missing. Reuse identical question/record forecasts across methods.
Keep separate the number of views required for each policy and
the amount of work done for this offline comparison.

## Questions and decisions

Primary is **Found versus Exact on Fold with Shared**. Require
at least .003 bits per subword extra present and .0015 balanced
(half present, half missing), both with positive lower bounds.
Require positive balanced gains over Forced and Original with
positive lower bounds. Allow at most .001 missing loss versus
Exact with a lower bound above −.002, and at most two percentage
points extra missing stories harmed versus Recent. Test transfer
to Rare with half the two gain thresholds and unchanged safeguards.
Test both proposal sets separately with Pointer, using the same
thresholds per proposal as Shared. Words is diagnostic.

Use 5,000 paired resamples by whole question, balanced by shard,
seed 5511. Use percentile 95% limits. A point miss is negative,
a bounds-only miss inconclusive. Report first and two-address
counts, harm, average costs, and decompose present gains into added,
lost, retained and unavailable addresses. These conditional slices
involve the evaluation labels, so they serve only for attribution.
No speed, free-generation or generalization claim.

## Qualification and checks

Bind the archived selections, validate each is a permutation of
the identical proposal slate and recover the F545 and F548 hit
counts. Confirm support and recent forecasts. Before admission
reproduce F546 Shared and Pointer on 128 RareKeys prompts with
both candidate orders and changed unseen future tokens. Require
equality of the visible scores, and invariance of final probabilities
to ordering within tolerance. Check synthetic decisions and the
whole-question pairing. Verify all candidate forecasts and final
scores in a separate process. Independently audit all outcomes,
including reconstituting both readers from the archived forecasts
or sufficient evidence and reconstructing the paired estimates
and costs on CPU. No new training or closed data.
