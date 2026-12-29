# 00107 · Can a third reader use two frozen visual comparisons?

**29 December 2026** · [C116](../00116-recursive-reuse/README.md) · [Admission rules](00107-recursive-reuse.json)

[C115](../00115-all-endpoints/README.md) repaired the address selector
by letting diagonal candidates compete. [C109](../00109-recombine-detectors/README.md)
showed an early benefit from reusing detectors which disappeared with
more practice. Can a new reader learn an order-sensitive composition
from two C115 outputs, including pairs of requests never supervised
together? Check final competence and short-budget reuse separately.

## Two boards and an ordered answer

Give independent boards A and B the same C113 frozen marker sender and
XOR receiver and the same C115 visual address reader within a start.
Each has four independently placed, striped markers on a 40 × 40 field
and its own four pictured cue tiles. Present two cue tiles per board.
Use C114's symbol keys. A request is one of the six marker pairs in
C113's canonical order. Let all 12 ordered candidates compete for each
request. Use all C115 All archives for starts 11401 and 11402 with
Contrast primary and Linear as control. Pin initial and final selectors.

The answer is **A only** if only A's requested markers differ, **B only**
if only B's differ and **equal** if both comparisons agree. Code these
as 2, 0 and 1. Exchanging the two board messages reverses the first two
answers. This tests both the relation and which board supplied it.

Each lower path publishes one continuous value, tanh of its comparison
logit divided by eight. Give a fresh C113 Cell(3) the two tokens
(value, role, 1) where roles are −1 for A and +1 for B. Its three outputs
are class logits. It sees neither pixels, cues, addresses nor lower
labels. The only supervision is the final three-way answer.

## Hold out families of paired requests

Group the six requests into horizontal, vertical and diagonal pairs.
Each scene has one placement and background per board and symbol.
Cross all 16 assignments of A with all 16 of B. Each of the four
ordered lower outcomes occurs 64 times. An always-equal answer and
the best answer given one operand alone each score 50%.

Practice only the 24 ordered request pairs from **different** families.
Use ten independently shuffled rounds of those 24 pairs, one pair on
one new scene per update. Withhold the 12 same-family combinations.
Every individual request is practiced on both boards. Training has
even offset sums. Test on 24 independent new scenes with odd offsets,
every allowed placement twice per marker and symbol, with all 36 pairs.
Keep seen and withheld combinations separate. Each held family has
all four combinations of the two requests on its two boards.

Use model and schedule seeds 11601 and 11602 (two starts). For board A
add 10000 and 30000 to the seed for training marker and cue streams,
for board B add 20000 and 40000. Use 50000 and 70000 for evaluation A,
60000 and 80000 for evaluation B. Setup uses 11600 plus these offsets
for 26 even and 24 odd scenes respectively. No overlap of backgrounds
with practice. Keep the closed exam sealed.

## Four matched arms

Start the same upper weights in all conditions. Keep all C113 cells
frozen. Use Adam at 0.005 for 240 updates of 256 final labels each.

- **Reuse** freezes the fitted C115 All selector at step 512.
- **Shuffle** freezes the same selector and redirects every chosen
  A comparison to its complementary pair of corners. This preserves
  each request family's frequency while dropping the requested operand.
- **Relearn** initializes the selector at the archived C115 step 0
  and trains it with the upper cell. Only address selection is relearned.
- **Continue** trains both as in Relearn starting at C115 step 512.

For every arm compute the same six frozen outputs per board assignment
and score all 36 candidate combinations in the upper cell. Weight the
three-way probabilities by the product of the two route distributions,
adding softmax mass across both orders of an unordered pair. Shuffle
permutes the first distribution before weighting. Minimize the negative
log of the resulting probability of the given answer. Expose no target
from a withheld paired request. Charge the candidate calls and state,
including optimizer overhead and the extra work to train the selector.
This matches exposure and forward evaluations. It does not equalize
backpropagation or pretraining. Report CPU time. Score the highest
scoring ordered route on each board and the single resulting upper
answer before updating and at each frozen test.

## Qualification

Repeat on the actual C113 and C115 archives for each board and both
placement parities. Require full marker recovery in all four windows
using C114 thresholds, every individual visual address and ordered
request correct, and every comparison retained with absolute published
value at least 0.6. A known setting of the exact upper cell attends to
A and B with role biases −8 and +8, forms their difference d and emits
(−d, 1, d). It must recover every class in every input group and reverse
the unequal classes when the messages swap. Test both held and practiced
pair types. Check all changed and unchanged targets after complementing
one request on each board. Substitution must reduce accuracy to half,
as must an equal-only answer. Verify all counts, batches, probabilities
and control signs independently. Requalify if these interfaces change.
Stop and diagnose if any [gate](00107-recursive-reuse.json) fails.

## Registered decisions

Save steps 0, 24, 48, 120 and 240. At 240 require Reuse for each
Contrast start to score at least 99% on each split and ≥95% in
every request pair × ordered lower outcome group (1,536 examples each).
Require ≥96% completely correct 256-answer tables, ≥99% standalone
addresses and ordered routes on both boards, and ≥99% accuracy on
swapped-message targets. For each single-board complement require
accuracy on original answers of 48–52%, at least 98% of required
answer changes and at least 98% stability when the target stays fixed.
Also report altered route identities. Any split across starts is
inconclusive for competence. Report Linear regardless.

Separately call reuse advantageous at 48 only if in **each** Contrast
start Reuse gets ≥95% of all withheld answers and beats both Shuffle
and Relearn by at least ten percentage points at matching updates,
examples and forward calls. Report Continue and whether Relearn later
catches up. Compare 73,728 withheld answers per start and 147,456 on
practiced pairs. Score all cases and those representable with both
correct unordered routes separately. A wrong pair loses a required
marker. Check a counterexample by flipping that missing marker.
No ratio on empty groups. Give no credit for correct answers alone
as evidence of correct addressing.

One comparison, CPU only, up to two compute threads and one hour after
lab start. No tuning. Stop for leakage, missing cases, a failed setup,
a changed frozen component, disagreement on scored outcomes with an
independent reconstruction, a completed comparison or the deadline.
