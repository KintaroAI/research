# 00039 · Learn when to trust the preceding order

**27 December 2026** · [C48](../00048-cue-reliability/README.md) · [C47](../00047-ambiguous-context/README.md)

In C47 the selector switched even on 389 strings where the order
conveyed nothing. Can binary edit feedback teach a learner to put
probability near one half on those strings while trusting useful cues?

## Inputs and exclusions

Reuse C47's two logged CPU streams, opposite cue conventions, known
dictionary and C44 Infer maps frozen at 1,278 trials. Rebuild the
two candidates from raw moves. On each 14-move practice trial use
only the observed order, random exploratory choice, subsequent edit
and its match bit. Compute both possible edits with the frozen skills.
If they agree the bit is uninformative. Skip it. Otherwise the bit
identifies the successful reading. Neither the hidden reading, BAB
rule, reliability, evaluator flags nor fitted C47 weights may guide
training. All fitted methods get the same usable observations.

For each pair subtract reading 1's counts of AB, BA, AAA, AAB, BAB
from reading 2's. Group proportional differences together by dividing
by the greatest common divisor and orienting the first nonzero entry
positive. For every 15-move test family exclude **all** practice
strings of its family and fit from scratch. Each test string is
scored once per seed per method in this primary comparison. Folds
share observations. Also show the ordinary split with all 429 shorter
strings for diagnosis. Refit nothing on test. Report coverage first.

## One mechanism and controls

Average six hypotheses with equal initial weight. Each of the five
word hypotheses expects XY to favor the reading with more copies of
that word at an unknown rate r, and YX to favor fewer at the same
rate. Equal counts imply even odds. A uniform Beta(1,1) prior on r
permits either direction and learns from all decisive bits with
unequal counts. The sixth hypothesis always gives even odds. Weight
hypotheses by their integrated likelihoods, including 1/2 factors
for equal counts. No privileged word or supplied rate. Commit the
probability of reading 2 for each order before seeing the test edit.

Compare with even odds, always 75% in the direction learned by a
single pooled cue-to-candidate vote, and the same pooled vote with
its own Beta(1,1) posterior mean. Pooled models use canonical candidate
rank, XY versus YX, and the same feedback, ignoring word differences.
Break an exact vote tie toward reading 2 for XY. Use the simulator
probability only as a scoring reference. Check invariance to reversing
the candidate presentation for the word model.

## Decision and stop

Use binary Brier score, squared error for the probability assigned
to reading 2, averaged over the exact eight equally weighted C47 cases
per conflicting edit. Lower is better. Report excess over the oracle,
confidence and calibration separately for informative and neutral
conflicts. Give full credit to equivalent boards regardless of the
predicted split, outside this denominator. Show individual families
and an equal-family sensitivity check beside edit-weighted scores.

Require lower primary Brier score than all three controls on each
seed. Also require mean probability on the favored reading above
62.5% on informative conflicts and mean maximum probability below
62.5% on neutral conflicts, the midpoint of even odds and 75%.
Report mixed or tied evidence as inconclusive for adoption. Stop on
missing support for either class, source drift, leakage, an invalid
inferred feedback bit, changed frozen state or failed independent
verification. Stop after the planned diagnostics. No tuning, new
data collection, changes to the frozen skills or closed exam.
