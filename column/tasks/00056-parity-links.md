# 00056 · Can a rhythm reveal inputs with no pooled association?

**28 December 2026** · [C65](../00065-parity-links/README.md) · [C34](../00034-four-links/README.md) · [C61](../00061-noisy-links/README.md)

Should we keep sorting senders by activity group for questions beyond AND?
For independent bits A and B of rate p within a phase, the covariance of
A with A XOR B is p(1−p)(1−2p). Rates 1/4 and 3/4 give +3/32 and −3/32.
The target rate is 3/8 in either phase. Pooling cancels both signs.
Taking absolute values before combining should preserve them. Independent
fair draws give zero with either true phase.

There is a trap. C34 excludes the candidate itself from the majority.
Its identical copy and the other operand still vote. Grouping by their
current values can create a signal on fair data too. Separate practical
prediction from the explanation involving a real rhythm.

## Paired histories

Reproduce the four visible C34 AND cases on 3201 and 3202 with both clean
and six flipped reports, including calls and probes. Compare every record
to the pinned archive. Run two **fresh** seeds 6501 and 6502. With the
same layout, draws, timing, Reserve learner and clean feedback, compare

- **XOR rhythm**, the main task. Eight receivers target the XOR of
  neighboring originals on the ring. No sensor noise.
- **XOR fair**, an external rhythm null. Set all rates to 1/2 throughout.
  Original copies remain aligned during discovery and practice.
- **AND rhythm**, the paired C34 rule on the new seeds.
- **Hidden XOR rhythm**, a separate inaccessible ring sharing the phase.
  No visible pair computes its target. Measure prediction and fallback.

Use C34's 24 senders, rates 1/4 and 3/4 alternating every 16 scenes
for the eight originals and copies, 1/32 and 31/32 for eight decoys.
At each scene each receiver forecasts with a leading pair's four-entry
table. Then reconstruct one binary report from the guess and correctness
bit. Update the leader and challenger. The learner never gets the rule,
phase, layout, target roles or a warning about separation. Check that the
existing set of ten two-input rules includes XOR (0110) and AND (0001).

After 128 scenes retain four senders, hence six pairs and their existing
ballots. Score each by sample size times absolute covariance with the
report. **Raw** pools scenes. **Adjusted** sums scores within low and
high activity among the other 23 senders. **Lag** groups by a single
stored bit, whether more than 12 of all 24 senders were on in the
previous scene. Start low. Ties between senders favor lower IDs.
Lag cannot condition on either current operand. Keep C34's **Fixed**
random lists, **Shuffled** derangement of Adjusted lists, **Open**
all pairs, and **Wide** all pairs with 28 checks through 128. Otherwise
check two pairs per scene. Charge sorting, extra state, pair calls and
training CPU separately. No claim of equal CPU against Wide.

## Measurements and decisions

After another 256 scenes let the copies draw independently at 385.
Score all 256 live predictions per receiver through 640. Score the
first 128, next 256 and full lifetime separately. Freeze after 384 and
640 and predict fresh C34 probes of 256 scenes each with or without
the rhythm and with copies aligned or separate. The main test is
**final fair with separate copies**, 2,048 predictions per seed.
The same test rows serve both XOR training conditions. Report lists
retaining both originals, alias leaders at 384, elapsed updates through
the last wrong pair or incomplete or wrong table after separation, and
failures to settle by 640. A tie or missing entry predicts zero. Score
every answer. Track strict votes, demotions and effects of substituting
the historical majority only as diagnostics.

For each ranking (Adjusted, Lag) require strictly fewer mistakes than
Raw on the final fair test, on live answers and on the common subset
with strict votes for **both** seeds. Require at least six of eight
lists to keep the original pair on each seed and more than Raw. This
allows two misses against C61's seven or eight intact lists. Call
mixed outcomes inconclusive for adoption. Report the same three error
comparisons against each other policy separately, including Wide.

Credit an external rhythm only if Lag passes on XOR rhythm, fails on
XOR fair, and at least 12 of 16 true inputs per seed have positive low
and negative high covariance under the true rhythm. If Adjusted passes
the fair null too, reject an explanation based on external rhythm alone.
Measure signed scores for both operands under Adjusted, Lag and true
phase, also after removing each operand's copy from the vote and after
removing both operands and their copies. These last three diagnostics
use evaluator knowledge only. Keep nominal phase labels on the fair null.

Stop for archive drift, nonfinite values, inconsistent traces or a
failed independent reconstruction. Repeat on CPU with a fresh output
path and require identical evidence, summary and offline viewer.
No closed exam, extra seeds, threshold tuning or training extensions.
