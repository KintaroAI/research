# F462 · Can a small guaranteed risk rescue an otherwise unlikely name?

[F459](../00459-recsa-ordinary/README.md) constrains a name
retriever to redistributing probability among 404 training-derived
name-like IDs. It protects all other words by construction. Its
initial results still show large harm on names. This test asks
whether protecting **every** local prediction can help.

## Per-token loss guarantee

Let r be Recent's vocabulary distribution and c Copy's distribution
conditioned on the name-like subset and then scaled by Recent's
total probability on the subset. Outside that set take c = r.
Let w be the previous Relative weight. For gain budget b bits,
mix r and c with weight min(w, 1 − 2^(-b)) on c. Every new
probability is then at least 2^(-b) times its old value. Even a
completely wrong retrieval can cost at most b bits on a name.
There is no bound on the improvement if a correct alternative was
assigned extremely little probability. The bound is per forecast
against the same local input and says nothing about compounding
over generated histories. Select **b = .04** before examining the
curve. This would bound mean additional cost at .0016 for a 4%
rate of eligible tokens in comparable text.

Replay all of F459 using archived ordinary logits. For all four
384-story panels recover the entire 10,000-ID distributions with
the frozen F420 reader. Restore the same F452 splices, Relative
weight and model on GPU 0. Diagnostic b values are .01, .10, .25,
.5, 1 and 2. Also compare unbounded Typed, Recent, Copy and Relative.
Same open cases. No new threshold selection.

## What qualifies as useful

Count F452's strict two-edit choices and F459's ordinary loss
and conditional loss on name-like IDs. Require 90% of Recent's
intact and 90% of Copy's interrupted counts at both lengths.
Keep both F459 cost guards, .002 bits overall and .05 on eligible
IDs, including upper 95% bounds. The .04 cap must hold at **every**
individual prediction. Check the bound for all candidate words as
well as each true one. Report intervals over the 120 windows
using F459's paired procedure and seed.

A two-way comparison can favor a name even if the probability
of generating it remains very small. Also report full-vocabulary
top-one and top-ten counts, correct ID geometric mean probability,
mean negative log likelihood and true-name loss changes by panel.
At 4K require at least .25 bits of true-name gain over Recent across
interrupted examples and a positive paired lower bound. At most
.05 bits damage on intact names, including the upper bound.
Report separately whether interruptions gain at least 20 outright
correct next-ID choices out of 768, with a positive lower bound.
Use PCG64 seed 4621 and 5,000 paired draws over the 384 underlying
stories, keeping both edits together. Count ties by the smallest
ID first. Priors, explicit names and evaluation vocabularies make
these counterfactual answers easier than general knowledge use.

Primary success needs retention, cost, bound and true-name gains,
including intervals. Explicitly distinguish the additional top-one
claim. Negative for a point miss, inconclusive for only interval
misses. Keep all secondary curves descriptive. Confirm F459 first,
check probability normalization and worst-case control under nearly
zero local probability and missing retrieval. Check alignment, ties,
preservation outside the mask and eligibility before admission.
Require fresh replay of all forecasts, per-token bound and CPU
audit of decisions. Failed integrity or a timeout stops this study.
