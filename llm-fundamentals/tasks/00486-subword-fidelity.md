# F498 · Does replay predict imitation better than prediction quality?

[F496](../00496-subword-replay/README.md) compared five
replacements for dense attention using only frozen weights.
Matching a head and predicting actual future words ranked them
differently. A candidate can move probability toward a correct
answer even when the original model was wrong. Check this
distinction over different text with the five methods fixed.

## Freeze everything

Use F435 DenseLong, F496 FP32 operation and the F257 streams.
Freeze the order based on relative head error on F496's single
validation capture. For each of validation and report skip all
positions previously scored in that split by F496. Also leave
one full unused 4,096-position row between the studies.
Use **16** validation windows at indices 2 through 17 and **64**
report windows at indices 17 through 80, each of 4,096 consecutive
next-word targets. Use one Dense reference and all five replacements
in every layer. No model selection, fitting or new policies.

Per position record the actual next-word loss, the top word and
the KL divergence, in bits, of the **entire** Dense output
distribution from each candidate. Compute log probabilities and
the weighted sum in FP64 on FP32 logits, vocabulary 10,000.
Report the fraction of first choices that change, improvements
and losses against the actual ID. A reader that changes few
choices can still become more or less accurate.

## Primary and secondary comparisons

Keep F496's three requirements for matching an order. Require
the same best alternative, at least eight of ten pairwise
comparisons correct and a paired lower 95% bound above five.
Count ties on report as misses. Resample whole report rows
5,000 times with replacement, seed 4981. Assess the head-error
ranking against **full-distribution KL** as primary. Assess
against **actual predictive cost** independently. Claim better
ordering for imitation only when the first passes, the second
fails, and the paired lower bound on the number of additional
matching comparisons exceeds zero.

Also rank five methods by validation KL and validation next-word
loss, once each. Break exact ties in F496 method order. Compare
both fixed rankings to both report targets with the same criteria.
Report changed first choices as another imitation measure.
Repeat for the last 1,024 positions per row using the corresponding
tail rankings, leaving the F496 order unchanged. Test F496's .02
bits and .005 error-rate upper margins for each replacement.
Show paired cost differences between all five alternatives so a
small ranking change can be distinguished from a practical loss.
Report negative for point misses and inconclusive for misses
only on uncertainty. Treat nonprimary analyses as exploratory.

## Accounting and checks

Require intact F496 controls and dependencies. Recover the first
window's original FP32 target losses and first choices for every
method exactly. Check log distributions and KL with independent
CPU softmax at fixed positions. Qualify mathematical fixtures,
including a deliberately poor reference and tied choices. Check
history boundaries, exact arrays and row offsets. Stop on any
perturbed reference, nonfinite price or materially negative KL.
Store a small fixed set of full logits to check again on CPU.
Recreate the outputs in a fresh process. Audit prices, uncertainty,
rankings, choices and work counts independently. Querying the
validation model requires extra forward passes, unlike the
archived NumPy-only ordering. No speed claim, timing comparison
or closed data.
