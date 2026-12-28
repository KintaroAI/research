# 00083 · Can a supported input pair replace the current leader?

**28 December 2026** · [C92](../00092-ranked-stop/README.md) · [C89](../00089-margin-stop/README.md)

C89 froze 188 correct leaders and made no wrong stops. At
four flips, 8402 L8, 8901 L4 and L8, and 8902 L8 never
qualified. Each held the correct relative table on the two
highest ranked senders at the end but used another pair.
Test whether a strong alternative can itself trigger a stop.
The four known misses motivated this proposal. A replacement
can also lock in a wrong conclusion on shorter evidence.

## Match C89

Replay Margin on C89's eight layouts with the same inherited
C80 upper readers. Add four fresh lower layouts, starts, signs,
walks and open probes, seeds 9201–9204 on the four C80 networks
8001–8004 respectively. Keep 1,024 scenes of practice, followed
by the same 512 recipient and 512 donor scenes per layout across
flip counts. Exclude all its walks and C80 history from probes.
Score four uniformly drawn distinct flips per step as the main
test. Keep one and two flips as controls for regressions.

Use [C87](../00087-agreeing-readers/README.md) practice. Predict
before feedback. Each upper XOR reader sees its own correctness
and sends its first answer, then whether it changed. Lower cells
see neither lower labels nor the intended pair. Align signs after
scene one. Skip teaching if just one reader changes. Rank all 24
senders by changes coinciding with both readers changing. Two
paid checks per active receiver each scene. Refine the four
senders every 128 through 896 as before when staying active.
Preserve continuing reads after release. No test feedback.

## One difference

- **Margin** freezes the current leader when it passes C89.
- **Ranked** considers the pair of the two highest ranked
  senders. It must already be one of the six retained pairs.
  Use only the votes it received on its own paid checks. If
  absent or short of evidence, continue ordinary learning.
  If eligible, freeze it immediately even if another pair
  currently leads. Never add a check, force an admission or
  change ordinary priority. Count the extra lookup.

At each 128-scene checkpoint through 896 before revising, keep
the exact C89 requirements. The second sender must beat the
third by at least four counts. Require 32 accepted observations
on the candidate, all four patterns at checked endpoints,
complete votes and a lead of at least four fewer errors over
the next Boolean fit up to complement. Keep its sign relative
to scene one and continue applying the agreed output offset.
At 1,024 record only a diagnostic. Never replace a leader on
the final probe. Compare every active prefix to Margin.

## Decisions

A replacement means a Ranked freeze on a different pair from
the current leader. Count immediate gains and harms against
the displaced leader. Also count lasting gains and harms
relative to Margin's final state. In both, a correct rule
means the intended pair and full table at the first scene's
sign. Keep initially correct, recovered later, both wrong
and never-released cases separate. Report actual upper gains
and losses during practice and on probes. Score swaps, lower
rules and errors up to one common sign per learned cycle.

Claim a transfer benefit at a given flip count only if, in
**each** of the eight replays as a group and the four fresh
layouts as a group, Ranked does all of the following.

- Correct at least one of Margin's eventual wrong rules,
  freeze no wrong rules and cause no immediate or lasting loss
  of a correct relative rule.
- Reduce aggregate upper test mistakes with no layout worse.
  Do not reduce any layout's count of exact oriented lower
  rules or intact paths.
- Spend no more total active training time and make no more
  live upper errors in aggregate.

If perfect final performance leaves no room, report a tie.
Assess safety separately by zero wrong freezes, zero immediate
or lasting harms and no extra upper test errors on any layout.
Show mixed or inconclusive results. Keep C89's separate
per-layout quality checks of at least seven exact rules and six
paths, at most 10% oriented lower and actual upper errors,
at least 1,800 donor disagreements with 80% joint successes,
at most 10% noise flips and at most 20% actual upper errors
over the final 256 scenes.

Price all updates, communication, storage, frozen reads,
readiness tests and CPU. Stop on broken controls, budget
violations, failed independent reconstruction or mismatch on
repeat of evidence, summary or viewer. CPU only. No tuning.
