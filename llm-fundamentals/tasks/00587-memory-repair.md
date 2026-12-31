# F599 · Let a predicted name choose the next read

## Decision and connection

F595 showed why writing an intermediate fact can help, using
supplied evidence. F598 retrieves one record after interruption.
Can that record now guide a second lookup, revise a stale city
and answer a question which the original reader could not
answer from its first record? Can a tiny helper learn to choose
the second address from the frozen reader's own predictions?
Keep one active context. Queries are a fixed program. No claim
that the model learned *when* or *why* to ask.

## Inputs and chronology

Use F598's two complete return streams, the actual F596 paired596
object cue and four stored B IDs. Reconstruct all writes and verify
their hashes, retrieved addresses and every first-stage answer.
Use the primary learned address, including its misses. On a miss,
abstain for the primary and report a separate fallback using F598's
literal clause key. No answer choices or inferred truth in live
reads. No raw history after recording.

Locations are a second kind of record indexed by person. A person
goes to different cities on Monday and Friday. The two relevant
people have opposite assignments. Represent each schedule by
a name ID, two day IDs and two city IDs. Record immutable versions
in time order. For each F598 visit draw new cities and a first
assignment randomly. One person gets one assignment and the other
gets its opposite. Ask about both days. They then exchange schedules.
Ask again. Shuffle day order per schedule. Neither person is named in
the first cue. No schedule is known during the owner prediction.
The earlier and current versions must both be tested. Include
intervening writes for other people and control for the most
recent related record. Keep unrelated records valid with the same
set of cities. Generate in fixed order at seeds 599 and 1599.

The two questions per visit, two object assignments, two visits,
two schedules and two days form **32 decisions per scene** over
128 held-out scenes. Keep the original role changes and both
orders in the score. Evaluate every condition on the same
stream. A call to read out a schedule sees a supplied frame
using just the address name, the schedule slots, the object and
day. It cannot read the previous owner log, the boxed events
or candidate list. This is a constrained interface to evaluate
compositional use of short summaries.

## Mechanisms

1. Primary. Qwen's unrestricted first token on A+B is the key,
   with no name list or confidence correction. Fetch the most
   recent eligible schedule by exact ID. Use a fresh Qwen call
   to pick the city. A wrong person really opens the wrong record.
2. A small learned address rule sees the same A+B vectors and
   object cue. It learns two coefficients on the cosine of the
   object with each A slot. Another four coefficients combine
   the cosines between slots across A and B. Softmax over clauses
   twice, marginalize over the intermediate choice, then take
   the most likely B clause. The second slot supplies the name.
   This gives the helper the two possible routes, a two-step
   structure and the location of the name. It gets no color,
   owner or city targets, no answer feedback and no test updates.
3. A hand-coded join matches the item and then its color exactly
   in the selected slots. Abstain if either is missing or
   ambiguous. Report the learned rule and fixed join also after
   the literal-key fallback. Hold the reader and cities fixed.

Train only the six scalar coefficients. Select one question per
F596 paired training scene (4,096, seed 599). Use original A
wording, original vocabulary and the same frozen teacher.
Fit the teacher's unrestricted choice of B clause, discarding
answers matching neither or both. No gold labels at fit time.
Report teacher versus truth separately. Use full-batch Adam
.05 for 512 steps from zero. Repeat with the same labels randomly
permuted at seeds 599, 600 and 601. A nearly zero coefficient
can still determine the correct argmax, so include confidence
and a margin score. Compare to a fixed positional join from the
object location and same-index B, to test the order shortcut.

## Costs and controls

One fixed-size current cue, one latest-before read per address.
Bound to two record reads except a separate first-key retry
on a miss. State every predefined operation, query, ID
conversion, fallback, context length, memory access and training
cost. Preserve zero-result cases. Sorting by expected answers,
permuting the archived alternatives at test, querying with a
known name or rerunning the reader after a failure is forbidden
in deployed arms. Oracle names and schedules are diagnostic only.

* Same predicted name but use its stale schedule from the first
  snapshot in the visit. Correct schedules change on half the rows.
  Count newly corrected and newly broken answers separately.
* Same two-step readout on an unrelated schedule and on the
  most recent relevant person's schedule irrespective of
  prediction. The latter gets privileged access to the pair.
* A broader one-pass read gets A, B and the most recent related
  schedule in the same context. It gets the same number of
  addressed records without conditioning its second read on the
  first. Also provide the same single call with the correct
  person's schedule as a diagnostic. Compare positions separately.
* Oracle owner and actual stored schedule on the short second
  call measure the downstream ceiling. A conflicting day,
  wrong owner or wrong version must fail the independent audit.

## Gates and stopping

Use the two 32-scene pilots first. Require literal token equality
of schedule prompts, latest-before checks on every write, no
leaked name on the first cue, correct older versions after
an update, and an exact positive and broken metric fixture.
On original vocabulary require 80% owner accuracy after lookup,
at least 85% of correct stored schedules read correctly (strict
two-city logit), and 50% of complete scenes on that oracle.
If needed qualify the readout with two equivalent prompts,
using “on Monday” or “on Friday” before vs after the city in the
schedule declaration. Select by complete scenes then rows then
city-first. Do not select prompts by actual route results.
Require finite gradients, some change on a disposable training
fixture and no reader changes. Freeze every setting at admission.
Report any weak new-vocabulary controls separately. Only open
data, never use the closed exam.

For the primary familiar arm require at least 75% of all rows
correct with the right first and second record, at least 30%
complete strict scenes and 20% in opposite order. Require
a positive lower 95% bound on complete-answer gains over stale,
unrelated, most recent and broader one-call controls. Bootstrap
5,000 draws of **scenes** with seed 5990. Score misses as errors.
Compare the trained helper to the frozen teacher across unseen
pairs, changed verbs and new words. Require a positive lower
bound over its teacher and the average shuffled fit for an
improvement claim, both on strict complete scenes and on
first-hop owner choices. Compare explicitly to the hand rule,
including a failure to exceed it. If training gains come from
a simpler prior call that out. Point misses reject the claim,
interval-only misses are inconclusive. Stop on invalid gates,
nonfinite results or deadline. Replay all predictions independently
and audit the saved decisions on CPU. A binary schedule with
fixed keys remains a structured reasoning demonstration.
