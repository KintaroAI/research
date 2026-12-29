# 00111 · Can single answers expose a hidden change in visual symbols?

**29 December 2026** · [C120](../00120-selector-online/README.md) · [Admission](00111-selector-online.json)

[C119](../00119-selector-swap/README.md) inferred the exchange of
two symbols from one complete 256-answer table, with a known
intervention time. Keep its exact frozen readers. Remove the
announcement and supply **one final answer per scene**. Can a
selector discover a changed map while keeping every unaffected
symbol correct? How long is identification genuinely ambiguous?

## Matched histories

Use starts 11601, 11602, 11701 and 11702. Restore C118's upper
reader at 48 and the corresponding C115 All selector at 512
as in C119, with both C113 Contrast cells fixed. Use fresh images.
No neural updates or optimizer. Give the learner a reliable old
visual system, the four output addresses and the 24 permutations
of those addresses. The new mapping, if any, is shared by both
boards and stays fixed after one abrupt switch. The unknown
switch may occur at any observation. Its presence, time and
permutation stay hidden from the primary selector.

Make one stream of 192 fresh paired scenes per start. Use
[C116 offsets](00107-recursive-reuse.md) with base seed equal
to the start plus 4000. Use even training offsets. The requests
in original coordinates use eight shuffled rounds of the 24
cross-family questions, seeded by the same base. Reverse either
ordered pair independently with a fair bit, using NumPy default
RNG at start plus 6000 for a 192 × 2 draw. Sample just one
marker assignment per board per scene, independently uniform
on 0 through 15, using start plus 5000 for the same shape.

Keep **every input pixel** and the order of questions fixed across
conditions. First read each pictured symbol with the old selector.
Map its original address to a candidate corner. Score candidates
using the two corresponding comparisons and the fitted upper
reader. For each observation commit to a map and emit one answer
before seeing its label. The sole feedback is a three-way label
computed from the actual marker assignments and current hidden
meanings. A candidate receives no address targets, lower labels,
counterfactual answers, scene indices or future observations.

Repeat each identical stream with each of 23 nonidentity maps
starting at observation 17, 68 or 124, counting from one.
Include identity at every nominal time. This gives 276 changes
and four distinct no-change controls. Identity replays at the
three times test the timed control's reset. Report swaps, three
changed addresses and four changed addresses separately. Only
the 72 swaps and 96 three-address changes have unaffected symbols.
These are paired counterfactual histories on four streams. They
are dependent observations.

## Four decisions

- **Wait** keeps the original assignment until a prediction
  contradicts it. At that label begin with all 24 permutations,
  removing those whose forecast disagreed. Intersect the
  survivors with each subsequent matching set. Keep emitting
  from the original map until one survives, then install that
  map for the next observation. Record the first mismatch
  and the first unique map.
- **Timed** does the same intersection beginning at the actual
  change or the nominal reset in a no-change control. All 24
  candidates remain available initially, including identity.
  It knows when to begin collecting evidence. It gets the same
  one label at a time and the same commitment rule.
- **Eager** uses Wait's detection and survivors. If the active
  map disappears, immediately use a survivor preserving as many
  original meanings as possible. Break ties by lexicographic
  order of the four destinations. Keep it until contradicted.
  Test the cost of guessing while the mapping is ambiguous.
- **Fixed** always uses the old map. It measures whether the
  end scores and addresses would reveal a missed change.

Each run begins with fresh state. Charge all candidate forecasts,
selector storage and runtime. Share identical visual predictions
across counterfactual histories. Do not use the held audit for
detection or model selection. The closed exam stays sealed.

## Qualification

Restore all four C119 visual paths. Repeat the original C119
held predictions, including reversed roles, then round-trip the
actual online frames and 24 fresh held scene pairs per start
(odd sums, all offsets twice). Check marker and symbol recovery
by role and corner, all requested ordered pairs, the six
comparisons and all 36 upper combinations on online images.
Check every lower outcome group and role swap over all 256
assignments per held scene and all 36 questions. Require exact
predictions throughout. Check every canonical online request
pair occurs eight times.

For each held scene and each of 24 cross-family requests, score
all 24 candidate maps across all assignments. Require each pair
of distinct keys to agree on exactly 96 or 128 of the 256 final
answers. Two distinct maps cannot preserve both unordered pairs
because the requests share one corner. If exactly one comparison
changes, agreement is half. If both change, each new comparison
is independent of the corresponding old one over uniform marker
assignments, giving agreement 3/8. Check both kinds, every start
and every question. Verify with explicit candidate answers.

Test prediction timing on one separate fixture per start.
Use held scene one and the original top and left requests on
A and B. Show three all-zero assignments. The first is unchanged
and the NW/NE exchange starts on the second. Next show the 256
assignment pairs in A-major order with pair (1,1) moved first.
Fixed must miss that fourth answer and 128 of the 256 answers.
Wait must detect on observation four, neither earlier nor later,
and resolve the exchange with no untouched loss. Check Timed
and Eager too. A no-change replay must remain perfect. Rebuild
all measurements independently. No episode of the main hidden
switch test runs before admission. Stop for any failed gate.

## Identification versus prediction

For each observation save the active map before feedback, the
prediction, surviving maps and updated choice. Independently
reconstruct feasible histories. Before the first old-key error
all 24 keys are possible for the next question, since the switch
may be about to occur. After this first error, all compatible
switches must have happened by then. A switch at that very
observation always fits the preceding old answers. The possible
current maps therefore match the intersection starting at the
first mismatch. Check this by enumerating possible onset times.
Compare with the intersection beginning at the known boundary.

Report detection delay and labels to first exact identification
from the switch, including the triggering observation, with
median, upper tail and maximum. Compare with Timed on the same
histories. A label used to choose a map earns no retrospective
credit. Report steps where an already identified map went unused.

Measure pre-feedback errors over the same first 48 observations
after each switch, as well as through stream end. For Wait and
Eager count the first mismatch separately. Preserving the old
key on every no-change history incurs that first error. For later
mistakes, separate unanimous possible forecasts, cases where
survivors disagree but exclude the emitted answer, and guesses
among plausible answers. A wrong forecast while the map is
ambiguous can still be avoidable. Count any error after unique
identification. Report every pre-switch error and every change
on stationary histories.

Measure unchanged addresses at every state including installation.
Check each untouched symbol independently and, on swaps, both
orders of its untouched pair. Count transient losses and
incorrect changes, including Eager's. For each final map score
all 24 fresh held scene pairs and all marker assignments,
73,728 same-family and 147,456 cross-family answers, separating
ordinary and reversed roles. Check all address choices. Both
roles share the same mapping. Any permutation preserves the
partition into same-family and cross-family questions.

## Decision

Require Wait to install the true permutation within **24 single
labels on every changed history**, at the first point of unique
identification. Require no false installations, no disturbance of
unaffected addresses or pairs, no prior or post-identification
errors, and every final held answer correct. Timed must resolve
all changes by 24 and Fixed must fail at least once per change
within 48 to support the comparison. Report how many histories
resolve within 12 as a secondary measure.

The one-round budget follows the qualification bound. Each
wrong key survives any additional independent assignment with
probability at most 1/2. For 24 labels, missing the first
contradiction has probability at most 2⁻²⁴. Summing the bounds
for each first contradiction time and 22 other nonidentity keys
gives at most (1 + 44 × 24) × 2⁻²⁴ for unresolved Wait in one
history under perfect readers. This argument assumes uniform,
independent assignments and a single noiseless permutation.

Report failure at budget if a threshold is missed. If a deadline
passes with multiple feasible maps, attribute the missed
identification to ambiguity and leave performance under better
evidence open. A compatible alternative does not excuse acting
against a consensus. One study, CPU only, at most two compute
threads and 76 minutes from lab start. Stop on leakage, verifier
disagreement, failed prerequisites, completion or the deadline.
No tuning, additional switches or noisy-label tests.
