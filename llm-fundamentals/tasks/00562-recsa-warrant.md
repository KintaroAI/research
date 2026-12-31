# F574 · Can a strong recent baseline safely admit a passage reader?

[F572](../00572-recsa-vspans/README.md) found complementary
benefits from reopened passages and exact continuations on
interrupted stories. But the full retrieval path had a cost
when the story never stopped. [F567](../00567-recsa-tape/README.md)
found no reliable advantage to opening a specific passage on
ordinary text, and [F569](../00569-recsa-echo/README.md) favored
a shorter literal memory in ordinary TinyStories. Start with the
short memory. Only increase trust in the full path as it accounts
for the previous observations.

## One rule, no interruption labels

Use all F572 triplets and both entire F567 streams of 512-step
forecasts in order. No new training or closed exam. The same
512-token clock governs every independent calculation. Reset
the posterior before each block, regardless of where a story
actually resumes. Each path uses F569 exact copy votes and
the original .95 mass on no copying for each suffix-length
band. The recent vote searches the most recent 512 successors,
full uses up to 16,384. F572 histories never cross. Unedited
streams retain the actual previous IDs including across block
boundaries. They reset only calibration. Never update on an ID
until all forecasts for that position are fixed.

* **Anchor** uses Local512 plus the recent vote. Keep Local512
  alone as well as F569's continuously calibrated recent vote
  on original text for comparison.
* **Copy** is adaptive Local plus the full vote. **Both**
  is F564 History plus the full vote, exactly as in F572.
  As in F564, History uses the four-bit test every 32 tokens.
* **Guard** is the likelihood mixture of Anchor (95% initial)
  and Both (5%). The only difference in **GuardCopy** is that
  Copy replaces Both. Update the mixing weights once per ID.
  Compute an equal prior pair and a 1% pair as sensitivities.
  Also test .05 with the posterior reset every 128 positions.
  No choice among these based on results.

The excess cost of Guard over Anchor over any prefix starting at
the reset is at most −log2(.95) bits. This does not constrain a
particular later suffix. Measure the highest excess per ending,
harm count and maximum single-ID loss as well as the means.

## Decisions

As in F572, compare matched endings of 128 IDs. Retain at least
80% of Copy minus Both on Interrupted, and 80% of that difference
less its counterpart with the source Removed. Use GuardCopy
minus Guard for the new differences. Require an average cost
over Anchor of at most .002 bits per ending ID for each of
Removed and Intact. On original streams require at most .00015
extra bits per ID over Anchor in each. Also compare to Local512
and the F569 recent vote with continuous calibration. Require
the point and lower 95% endpoint of all benefit margins to
be nonnegative. Point failure means negative, interval failure
alone means inconclusive. Test alternatives separately.
Report a separate value test for the true passage on natural
text. Replace only History with F567 Displaced and Adjacent
in Guard. Require .0005 saved per ID against each of those and
GuardCopy, with lower endpoints above zero. Use the same paired
5,000 draws of triplets as F572, and the same 5,000 circular
32,768-ID block draws as F567 on each original text.

Require all source hashes, calibration and clock tests, planted
late and early regime changes, posterior independence, agreement
with prefix evidence and threshold tests before running. Replay
from scratch. A separate CPU audit must verify the posterior
calculations and decisions. No claim of saving compute. Even
the protected path pays for Both whenever F564 would look.
