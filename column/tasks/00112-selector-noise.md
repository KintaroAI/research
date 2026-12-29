# 00112 · Can the visual selector learn through occasional wrong answers?

**29 December 2026** · [C121](../00121-selector-noise/README.md) · [Admission](00112-selector-noise.json)

[C120](../00120-selector-online/README.md) installed the correct
symbol permutation after 2–11 individual labels. Its exact
elimination rule relies on every observed answer being correct.
Keep the visual forecasts frozen and corrupt each feedback label
independently with probability 5%. Can a distribution over the
same 24 keys retain the new meanings and protect the old ones
that still apply?

## Same images and timing within a comparison

Use all four C120 warmup readers with starts 11601, 11602,
11701 and 11702. The two trained visual systems and all neural
weights are unchanged. Repeat [C120 generation](00111-selector-online.md)
with **100000 added to each start for all image, request order,
orientation and assignment streams**. Keep the original selector
and symbol identities. Each of the four fresh 192-question
streams uses one independently sampled assignment per board per
step and all cross-family request pairs eight times. Reserve
24 fresh odd-offset scene pairs for the same final held audit.

Use all 23 nonidentity maps and the three first changed
observations 17, 68 and 124. Also run one identity history per
stream. The camera inputs are pixel-identical across alternatives.
No selector knows the switch date or whether a switch will occur.
Each gets the same four-address vocabulary, a reliable initial
assignment and 24 candidate forecasts based on those pixels.

For each stream evaluate one clean copy and four independent
noise draws. Use NumPy default RNG with seed equal to the
original start plus 800000 plus 1000 times the draw number
0 through 3. Draw 192 integers from 0 through 39. At 0 add
one and at 1 add two to the true class, modulo three. Otherwise
keep it. This makes either wrong label equally likely. Pair
the draw across all maps, dates and decisions on the same
stream. The unknown true class stays available only to the
evaluator. Report realized noise, also in the first 24 labels,
and keep all draws regardless of outcomes.

Each method predicts one class from its active map before seeing
the single observed answer. Changes take effect on the next
question. No feedback on intermediate addresses, comparisons
or alternative assignments. The offline held audit never enters
the update. Keep the closed exam sealed.

There are 276 clean and 1,104 noisy changes, plus four and
16 respective stationary histories. Count paired differences
on these histories. The same four streams and 16 noise draws
support all the alternatives. Never treat them as thousands
of independent trials.

## Three fixed decisions

**Wait** follows C120 exactly until an empty set. Start with
the original assignment. Collect evidence starting on the first
contradictory answer. Intersect the surviving maps after every
answer and install a key only when unique. Continue to check
answers after installation. C120 would stop if all maps were
ruled out. For scoring, freeze on the last active map and
record the first empty step. Keep charging every prediction.
If that frozen key remains correct, give it behavioral credit.

**Retry** follows the same rule. If the intersection is empty,
start a new set from all keys compatible with the latest
answer. If none agree even in isolation, clear the evidence
and resume collecting at the next contradiction of the
active map. Keep the current assignment until unique evidence
supports another. Count every reset. This tests a simple
repair without a noise likelihood.

**Soft** stores 24 probabilities. Initially give the original
key all mass. Before each observation move 1/192 of the
remaining original mass to the 23 other keys, uniformly.
They are absorbing states. Multiply each predicted mass by
0.95 if the observed answer agrees with its forecast and
0.025 otherwise. Normalize. When a key has posterior mass
at least **0.99**, use it from the next question. Otherwise
keep the existing assignment. Allow another selection if
the posterior later favors a different key, including the
original. Emit the active map's prediction throughout.

Soft uses the true corruption rate in the noisy condition
and keeps that same assumed rate even on clean data. The
hazard assumes about one expected waiting time per stream,
with probability (191/192)¹⁹² of no switch. The prior differs
from the chosen test dates and relative counts. The 0.99
threshold reflects the strict address goal in C116–C120.
No change or noise indicator, feedback confidence or alternative
forecast mixture is supplied to any method.

## Falsification before admission

Preserve C120's input checks on all four new streams and fresh
held scenes. Rebuild the visual path from saved weights. Require
perfect individual markers, symbols, ordered choices, all six
comparisons and upper outputs on the 36 candidate combinations
with exchanged roles too. Check all held outcome groups and the
96 or 128 agreements per 256 labels for distinct mappings on
each cross-family request. Require eight visits to each question.

Check the corruption channel on all three labels crossed with
all 40 draws. Require exact 38/1/1 counts and unchanged clean
outputs. Reconstruct all 16 masks. Require at least one
altered label per start pooled over the first 24 post-switch
labels of the three possible windows and four draws, and per
switch date pooled over starts and draws. Require at least
one altered label among the first 16 steps across all draws.

Use C120's scripted NW/NE exchange and no-change fixture,
including three initially uninformative observations. Repeat
with the first feedback label changed to an impossible class.
Require exact Wait to empty at one and hold the original map
thereafter, while uncorrupted Wait identifies the new key.
Check C120 identity on the clean fixtures. Require Retry and
Soft to recover the exchange on both fixtures, preserve both
untouched addresses and keep identity on both stationary
fixtures. On impossible feedback Soft must retain exactly
the predicted prior within 10⁻¹². Check predictions precede
feedback. Independently recompute posterior trajectories from
the likelihood sums over all switch dates, allowing no switch
and a switch on the current question. Require absolute errors
at most 10⁻¹⁰ and identical decisions. Confirm shape, scorer
and channel controls before admission. Keep these scripted
fixtures separate from the main histories.

## Measures and decisions

The primary measure is **stable recovery by 24**. Starting
with the state after the 24th post-change answer, the installed
key must match the true permutation at every remaining state.
Count delays from the switch through the answer that led to
permanent recovery. Report unrecovered histories separately.
Also score stable recovery by 48, final key, median and 95th
percentile delay among final recoveries. Inspect first changes,
incorrect installations and later reversals. For Soft record
true-map probability at 24. With wrong feedback possible, a
high posterior does not establish logical certainty.

Use the true class, never the corrupted one, to score errors
before the switch, over the first 48 changed observations and
through stream end. Score all stationary answers. Count false
switches and histories affected separately on unchanged streams
and before changed observations. Count any transient wrong
unchanged symbol as a lost history, starting with the state
just before the first changed feedback and ending with the
last update. Report the untouched pair on swaps too. Cases
with no untouched symbol have no protection score. Report all
three methods by start, date, number of changed meanings, and
whether the first 24 labels include a corruption. Verify every
final map on the full fresh held split as in C120. Report
model calls, selector state and CPU time.

Require Soft to reach stable recovery by 24 on **at least 95%
of changed histories on every start**, on clean and noisy data
separately. In each condition require at least 99% of eligible
histories without any loss of unaffected symbols and zero false
changes on stationary streams or before a change. Require
fewer noisy errors in the first 48 than Wait on every start.
These thresholds allow occasional delayed recovery under
noise but demand much stronger retention. Report Retry even
if it is better. Clean Wait must reproduce C120's recovery by
24, no false changes and no untouched losses on the new starts.
If it fails, leave the comparison to C120 inconclusive. A missed
Soft gate with qualified controls is a negative result.

One study, CPU only, at most two compute threads and 76 minutes
from lab start. Stop on a failed prerequisite, changed frozen
path, unavailable subgroup, leakage, verifier disagreement,
completion or deadline. No tuning or additional corruptions.
