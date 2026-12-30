# F354 · Compare the two requests before choosing a neighbor

**Same seed and schedule as F345 on the 3090 · open diagnostics**

In [F345](../00345-subword-twoside/README.md) Ordered reached 56.14%,
yet picked the same passage in 84.76% of pairs. Of the changes most
were in the correct direction. There may be good directional information
underneath a general preference for one candidate. Diagnose the existing
model first. Then test a single architecture change.

## Read without fitting

Let u be the predicted vector for the requested direction, v the prediction
from the same visible span with the other direction, and a and b the two
real neighboring target vectors. Use (u − v) · (a − b) to score a ahead
of b. This makes a joint assignment. Swapping the request forces the
opposite answer, so count it as one decision. Report both positions
separately. Use the previous tie tolerance and count half credit.
Keep F345's independent request accuracy in a separate column.

An assignment can use stylistic clues in a and b alone. For a control,
swap the pair of forecasts with the next eligible passage, keeping
the same position. This leaves the target candidates intact. For a
second control use the mean of all other forecast differences at that
position. Keep the same normalization and batch statistics as F345.
Count separately the decisions where both raw forecasts preferred
the same candidate. Do not use this subset for the main decision.

**Primary**. On the original 1,348 passages require Ordered relative
accuracy ≥60%, ≥55% at each position and positive 95% paired lower
bounds over independent Ordered, both displaced controls and relative
Coin. Use F344's 5,000 paired draws of groups of eight. Report Mixed
and Sibling as diagnostics. Uncertain intervals alone give inconclusive.
Even a pass is recognition from two known candidates on a reused panel.
Neither the original training decision nor single-request ability changes.

## Learn with independent prediction heads

Use F345 Ordered and Coin with their shared prediction network as the
baselines. Repeat those arms from scratch with separate MLPs for previous
and following. Copy all of the existing 128 to 512 to 512 projection to
a second head before training. Keep the key shared, use the same direction
vectors, and leave the prediction target, losses, data, teacher, rates
and 8,192 updates unchanged. Name these Split and Noise respectively.
Assign by request, including when the request is reversed. The prediction
head count doubles, the operations per direction remain unchanged in kind.
Use F345 stopping and verification rules including the 90% validation
threshold at both 2,048 and 4,096, and 90 minutes per stage.

**Secondary**. Require Split to pass the same independent-request rule
as F345 with positive paired bounds over Ordered and Noise in addition
to Mixed and Sibling. Apply F345's preservation floors against Ordered.
Also report the primary relative rule on Split vs Noise. Disclose
training time and the extra parameter count. A stopped arm cannot pass.

Test exact position swaps, ties, common preference removal, accidental
success on target-only order, disjoint gradient paths, cloned weights,
old first losses and the teacher update. Reproduce both F345 checkpoints,
including old request scores, before admission. Stop on lineage errors
or nonfinite data. Verify each model from disk and independently recount
the decisions on CPU. No closed exam and no new tokenizer.
