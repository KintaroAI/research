# 00109 · Will a tenfold smaller selector step preserve the addresses?

**29 December 2026** · [C118](../00118-selector-rate/README.md) · [Admission](00109-selector-rate.json)

[C117](../00117-release-selector/README.md) delayed updates of a fitted
selector for 48 steps. Its four delayed runs finished perfectly but
lost addresses on 7, 12, 9 and 8 updates. Changing when the selector
started left its first displacement near 0.1. Test whether reducing
just the selector rate removes the interruptions.

## Paired schedules

Repeat [C117's delayed protocol](00108-release-selector.md) on CPU.
Keep the two frozen C113 Contrast backbones, two fitted C115 All
selectors at 512, the same four upper starts and all C117 streams.
Run 11601, 11602, 11701 and 11702 with their original symbol keys,
image generators, request schedules, trial counts and held poses.
All four starts have already been examined. They form a paired
diagnostic, with no new confirmation set.

Use one shared selector across the boards. In both arms freeze it
through upper step 48, then allow 192 Adam updates. Keep the upper
optimizer's 240 steps at 0.005. Start the selector's optimizer clock
at release. **Standard** uses 0.005 on the selector. **Small** uses
0.0005. Change no other setting. Require identical histories through
step 48 including pre-update scores. At 49 require identical upper
weights and selector displacements in ratio 0.1 to within 10⁻¹⁰.

Each update receives 256 final labels for all marker assignments on
one pair of independently cued boards. Practice 24 cross-family
requests ten times each, one per paired scene. Marginalize all 36
candidate comparisons with their route probabilities. Use no address
or individual comparison supervision. Score hard choices before
updating. Keep the closed exam sealed. Count forward work, optimizer
updates and state, total errors during practice and CPU time.

First reproduce Standard on **all four** starts. Require exact
agreement with the C117 archives for all 241 parameter snapshots
and optimizer counts, 240 pre-update records, every held route
and all nine upper test summaries before testing Small.

## Qualification

Requalify the C116 visual path on 26 even and 24 odd pilot scenes.
Repeat the 186 upstream checks, including marker and pose coverage,
all addresses and ordered choices, correct signed operands, the
known upper reader, equal-only and complementary-request controls
and exchange of the upper messages.

Independently restore C117 Delayed at 48 and the first loss on each
start (55, 49, 53 and 49). Read all held symbol tiles again. Require
every address and ordered request at 48 and the exact lost counts
per role at the next specified snapshot. Require nonzero first
selector movement after 48 on all four.

Run a separate synthetic fixture using the C117 fixture dimensions,
random cells and independent inputs with seed 11800. Check the
frozen boundary, uninterrupted upper state and both first selector
updates with their exact size relationship. Require nonzero movement
above 10⁻⁸ in the fixture. Reconstruct all qualification evidence
independently before admission.

## Decisions and diagnostics

Use C117's retention threshold without change. Score all 96 addresses
and 144 ordered requests on **each board** on held images after
every update. A hit rate below 99% on either signal or board at any
step 49 through 240 fails retention. Report exact errors, intervals
below threshold and collapse to one unordered pair separately.
Report the minimum signed address margin across all tiles per step,
the true corner score minus its strongest rival. This is a diagnostic
only. Count updates that change weights and the first, maximum and
final Euclidean displacement of the selector.

Evaluate full upper predictions at 0, 24, 48, 49, 52, 72, 120, 192
and 240. Score all 73,728 withheld same-family answers and all
147,456 practiced cross-family answers separately. Report eligible
cases with both unordered requests correct. Flip a missing marker
to verify every wrong route at those checkpoints.

Require the same [C116 final gates](00107-recursive-reuse.md) on
both splits. Require ≥99% answers, standalone addresses, ordered
routes and swapped-role answers, ≥95% in each request pair × ordered
outcome group and ≥96% perfect tables. Complementing either single
request must yield 48–52% accuracy on the original labels with ≥98%
of required changes and ≥98% stability when answers should stay put.

Claim continuous retention on these four starts only if Small moves
the selector after release on each, has no routing loss through 240
on any and passes all final gates. No movement or a comparison without
reproduced interruptions leaves the effect untested. Record any loss
even if transient. Never infer adaptation from the unchanged mapping.

One CPU comparison, at most two compute threads and one hour after
lab start. Stop for any failed qualification, leakage, changed frozen
path, missing cases, disagreement with the saved reference or
independent reconstruction, the completed comparison or the deadline.
Do not tune or add rates.
