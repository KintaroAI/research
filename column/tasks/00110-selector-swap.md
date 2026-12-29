# 00110 · Can a protected selector learn two changed symbol meanings?

**29 December 2026** · [C119](../00119-selector-swap/README.md) · [Admission](00110-selector-swap.json)

[C118](../00118-selector-rate/README.md) eliminated brief losses
after release by reducing the selector rate from 0.005 to 0.0005.
Keep that exact visual path and schedule, but exchange the meanings
of the two symbols for the **top** corners. Can the slower updates
learn the change while preserving both bottom addresses?

## Intervention

Use all four C118 starts. Keep the shared C113 Contrast sender and
comparison cell frozen and the corresponding C115 All selector at
512 to begin. Repeat the original first 48 upper-only steps at
0.005. Check against the C118 trajectories, including optimizer
counts. The upper Adam clock and moments continue across the change.

At the next step exchange which symbols request NW and NE on both
boards. SW and SE retain their meanings. Generate the symbol images
as before and exchange only the assignment of tiles to questions.
Keep the intended corners, board pixels and answer labels fixed.
A request comparing the two top markers now reverses order, preserving
the comparison. Each vertical or diagonal request now uses one
changed symbol. Reading it by the old key omits a required marker.
A bottom request uses neither changed symbol. Check each case.

Use C118's existing C116 and C117 seeds, markers, symbols and
request order for the first 192 post-change steps. Test on the
same 24 held scenes per start with odd offsets and all marker
assignments. At 192 this isolates the meaning change relative to
the previous stationary comparison. Then give another 288 updates
on fresh paired scenes. Add 300 to each start for this extension,
using the same [generator offsets](00107-recursive-reuse.md) and
the first 12 shuffled rounds of a new 24-request schedule. All
training offsets have even sums.

The total 480 post-change steps comprise 20 complete rounds. Each
round uses every cross-family question once, one paired scene and
all 256 marker assignments per question. Each role receives every
individual request four times per round. Withhold all 12 same-family
combinations. Compare 73,728 withheld and 147,456 practiced answers
per held evaluation per start. These share scenes and routes.
The closed exam stays sealed.

## Main arms and acquisition control

All four continuous-parameter fits use the C116 marginalized final
answer loss, identical training streams, the same upper initialization
and 0.005 upper rate, and no address or comparison feedback. At each
step record hard choices and answers before the update. Keep all
36 candidate combinations in the marginal. Initialize selector Adam
at the change. The learner receives no changed-symbol indicators.

| Arm | Visual selector after warmup |
|---|---|
| Frozen | Original weights, no selector updates |
| Standard | Original weights, Adam at 0.005 |
| Small | Original weights, Adam at 0.0005 |
| Restart | Restore C115 step 0, Adam at 0.005 |

Restart isolates learning from the original untrained initialization
at the same budget and tests whether the existing supervised
interface can learn the new mapping. It deliberately discards the
old selector at release. In every arm keep scoring changed and
unchanged symbols separately. Record selector movement, upper
and selector update counts, state, predictions and CPU time.

Also include **Rekey**, a narrower control for feedback sufficiency.
Keep the selector and upper cell frozen at the original step 48.
Decode each cue to its original corner. Consider all 24 bijections
of those four outputs to the four current addresses. Assume a new
permutation can begin at the intervention. Give no information on
which symbols changed. Start by reading the original key. For each
candidate count hard upper errors after the 256 answers arrive,
using the candidate mapping on both roles. Keep the identity until
exactly one candidate has zero cumulative errors. Lock that map
from the next step. Keep reporting the full candidate error traces
through the first round and verify the learned map through the rest
of practice. This tests a discrete readout with a fixed task and
explicit permutation hypothesis. Charge the extra candidate work.
It does not test whether the neural optimizer can find this solution.

## Before admission

Use the actual C118 step 48 checkpoints on all four original held
streams. Round-trip every marker and tile, all 16 × 16 assignments,
all six requests per board, both placement groups and all four
ordered comparison outcomes. Reconstruct the first 24 practice
steps after the intervention as a fixed diagnostic with no neural
updates. Check coverage over both roles and every request.

Require perfect original addresses, ordered choices and every
upper answer and role swap on held scenes. On changed cues with the
original key require 0/48 changed and 48/48 unchanged addresses
per role, 24/144 ordered and 48/144 unordered choices. Require
zero errors for the untouched bottom comparisons and a reversed
top order. Require the old answer counts to be 43,008/73,728
withheld and 67,584/147,456 practiced. A known NW/NE exchange
of the selector outputs must restore every address, ordered route
and answer, all changed and stable responses to complements and
swapped-role targets. Check every subgroup, not just means.

On each first practice round require all 24 candidate keys to be
scored using only final answers. Require the correct key to be
uniquely error-free by 24 questions and the learned Rekey solution
to pass every held table. Report the earliest resolving update and
the runner-up error count. For each role the old and new keys
must disagree on half of the lower comparisons for the 16 vertical
or diagonal questions and agree on the eight horizontal ones.
Separate the 16 informative changed endpoints per role from eight
changed endpoints in order-reversed top requests.

For the fixed warmup networks also measure the derivative of the
marginal final loss on that practice round. For each changed symbol
compute the decrease in loss predicted by raising the new address
logit and lowering the old one equally. Report signs and sizes by
informative or reversed request. Compare PyTorch derivatives with
a direct NumPy sum over the 12 × 12 ordered route posterior. Gate
numerical agreement only. A weak local derivative and an ambiguous
mapping are distinct. Discard all diagnostic states and restart
every arm independently after admission. Verify the measurements
independently. Stop for any failed prerequisite.

## Decisions

Use step 0 immediately after the change without new feedback.
Evaluate hard addresses and ordered requests after every step.
Evaluate full upper decisions at 0, 1, 24, 48, 120, 192, 240, 360
and 480. Score final answer accuracy, completely correct tables,
worst request pair × outcome group and role swaps on both splits,
and both single-request complements. Score representable cases
with both correct unordered requests separately. Verify missing
marker witnesses on the others. Report top-order errors separately
from errors that change which markers are read.

Call the mapping acquired at a budget if all the [C116 final gates](00107-recursive-reuse.md)
pass there, and throughout the last 24 steps each changed symbol
has at least 99% correct single addresses per role and each role
has at least 99% correct ordered requests. Report first full round
of continuously correct changed addresses and first round with
all addresses and ordered requests above threshold. Protect the
two untouched symbols only if **each** has at least 99% correct
addresses per role and the bottom request is at least 99% correct
on each role at every state from intervention through budget.
Groups of 24 must have no errors. Count affected steps and
worst scores even if a later check passes.

Primary success requires Small to acquire and protect on all four
starts at **192**, with actual selector updates, frozen failure,
and a working Rekey control. Score the same criteria at 480
separately. Report the two comparisons against Standard and
Restart regardless. Failure with a working Restart distinguishes
a relearning problem from inability to learn in that budget. If
Restart also fails, leave neural learnability at that budget open
unless another neural arm acquired the task. Infer no adaptation
from stable unchanged routes or a late aggregate score alone.
Do not generalize beyond this one permutation and these four
previously seen starts.

One CPU comparison. Up to two compute threads and 75 minutes from
lab start. Stop for a failed setup, leakage, missing groups,
changed frozen models, failed warmup reproduction, disagreement
with independent reconstruction, a completed study or the deadline.
No tuning or additional permutations.
