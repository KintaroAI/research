# F502 · Does imitating the dense model keep the same name decisions?

[F498](../00498-subword-fidelity/README.md) found the order of
five attention replacements matched full-distribution disagreement
on ordinary words but differed on actual prediction. Test the same
order on edits of a specific fact, holding the model frozen.

## What changes

Rebuild the [F431](../00431-recsa-distance/README.md) 128
preselected open stories, both name variants, retokenized as
in F258. Keep the same 3,072 filler IDs for each story and
the same placement boundary. **Lead** puts filler before both
mentions. **Gap** moves the same filler between them. The two
variants in Gap end with identical 1,024-ID suffixes. One
earlier name changes. Never send its location or identity,
the paired alternatives or the answer into routing. Use only
the hidden state at the question to score the next ID.

Use F435 DenseLong, FP32 with TF32 disabled, four layers and
exactly F496 Full, Local, Recent, Mean, Tree, Time8. Batch
independent heads and make the 10,000 logits only at the
answer query. Reproduce original single-item F496 results on
a fixed example for every policy. No additional stories,
optimizing, model selection or training. The closed data
remain sealed. The aim is preserving decisions on the same
panel. This does not test transfer to unfamiliar stories.

## Scores

Keep log probabilities in bits using float64 normalization of
FP32 logits. For each name pair, a **strict** win requires the
corresponding name to outrank its alternative under both edits.
Count identical wins, lost wins and new wins relative to Full
and Local. Report paired changes in strict wins and correct
top choices over the full vocabulary including the cases lost
and gained. Count both-edits-correct top choices. Report KL
from Full to each candidate, the fraction of first choices
changed and each actual name's loss. Save complete query logits.

For each cue measure the log odds of the first name over the
second. The directional effect is half the change in this
quantity from the second cue to the first. Report the mean,
median, strictly positive count and count above .1 bit.
Tiny changes in probability are distinct from selecting the
right name under both edits. Show this distinction even on
Gap. Separately compare each method's directional effect
and strict wins to Local.

## Decisions

Freeze the validation head order from F496, Time8, Tree,
Recent, Mean, Local. [F498](../00498-subword-fidelity/README.md)
confirmed this order on ordinary prediction KL. The **primary**
question is whether this predicts retention of the *same* Full
wins on Lead. Rank by number of the 128 stories both solve.
Require a unique predicted best and eight of ten strict
comparisons, with lower 95% endpoint above five. Count ties as
misses. Also show this test for total strict wins, top-choice
accuracy and agreement with Full, and KL. Those are exploratory.

For each alternative separately compare its win count with
90% of Full's wins and its retained Full wins with the same
threshold. For a pass require nonnegative differences including
the paired lower limits. Report these decisions independently.
Report gains over Local separately with paired bounds, including
whether the lower bound clears zero. A point miss is negative.
Passing points with unresolved bounds are inconclusive.

Resample 5,000 times with seed 5021. Keep both edits,
placements and policies together on each draw. Match the 32,
32 and 64 original story counts by resampling within groups.
Require at least 64 Full strict wins to interpret retention for
a placement. If Gap misses that prerequisite, give descriptive
scores only for Gap. Do not infer that a replacement lost an
ability that Full did not demonstrate.

## Setup and cost

Pin F257, F258, F431, F435, F496 and F498 data, outputs and
code. Recover F431 story IDs, cuts, cue, target and exact
prompt offsets. Keep the same F435 checkpoint and rotary table.
On shared GPU 1 compare against the original 3090 Dense FP32
reference over the first F496 report row. Allow .0001 bit
per position and at most one changed first choice. Require
the [F499](../00499-recsa-swap/README.md) Full Lead control
of 78 strict wins. This is a control count from the setup of
that concurrent study. Do not require unverified F499 outputs.
Recheck the first story against original F496 single-sequence
inference for each arm within .002 logit and identical top
choice. Perturb every future token after the question and
require exact forecast invariance. Check ties, swapped evidence,
no influence from a hidden cue outside Local's receptive field,
misleading counts, intervals and outcome boundaries.

Stop on a failed prerequisite. Record logical prompt, layer and
query work. Keep F496's binary policy and original costs per
head. No timing comparison. Repeat in a fresh process, and
rebuild inputs, scores, choices, pair identities and all
decisions in a separate CPU audit.
