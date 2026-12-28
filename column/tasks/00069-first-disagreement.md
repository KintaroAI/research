# 00069 · Can one distinguishing observation select an already learned pair?

**28 December 2026** · [C78](../00078-first-disagreement/README.md) · [C76](../00076-held-messages/README.md)

On C76 Ambiguous, 16 of 32 receivers were always wrong off the
practice half. Their second solution was also fully learned.
Can a local switch after one distinguishing feedback bit repair
the route without changing either table? Measure how long any
advantage over continued voting lasts.

## Usable rule

Recover all six final upper pair histories per receiver on each
C76 Ambiguous Learned layout (7401, 7402, 7601, 7602). Require
the original digests, predictions and lower leaders. Use no
held scores for initialization. Freeze lower leaders and upper
sender positions. Choose two upper readers before seeing any
continuation input. Take the top two from the existing six
priority keys, with lower pair ID winning ties. This choice is
blind to sender roles, training labels beyond the stored state,
probe data and the upcoming scenes. Charge one six-key ranking
per receiver. No prediction from the other four is allowed.

Check after selection that both tables had at least 32 observations,
all four patterns and zero contradictions. Verify which of the
two C76 solutions each implements. A missing supported solution
is a failure of retrieval. Never replace a choice with the true
partner or scan predictions for a better answer.

| Policy | Two readers | What may change |
|---|---|---|
| Hold | Initial top two | Nothing |
| Switch | Initial top two | Select the correct reader after each disagreement |
| Confirm | Initial top two | Switch after two consecutive disagreements favoring the rival |
| Count | Leader and least checked other | C72's ordinary updates and priority |
| Rank | Current top two by priority | Same updates and priority as Count |

Both fixed readers predict before each correctness bit. Agreeing
forecasts leave the route and any pending confirmation unchanged.
A disagreement favoring the current reader clears confirmation.
A disagreement favoring the rival sets it or, if already set,
switches and clears it. Switch omits this delay. No component
updates under any frozen rule. Rank isolates which two pairs get
checked. Count and Rank may change the current readers as usual.

## Experience

Use 512 new scenes per continuation. Randomly choose a first event
between 33 and 96 inclusive for each layout. The eight event
offsets from it are **0, 129, 258, 259, 260, 261, 262, 263**.
This separates single events by 128 ordinary scenes and then
tests a burst with a long familiar tail. The learner sees no
event times, parity, route identity, correctness of the unchosen
reader or corruption flag. Only the actual prediction gets one
correctness report. Score before any switch or update.

Use all four counterfactual streams on every layout. Keep shared
scenes and all targets matched across methods. A false report
inverts the single correctness bit for each receiver on that scene.

- Clean uses a different C76 withheld vector on each event.
  Other scenes are familiar.
- FalseFirst changes only the first event report in Clean.
- Quiet has only familiar scenes.
- FalseFamiliar changes only the corresponding report in Quiet.

Keep all raw scenes new including relative to C76. Use the
actual frozen bottom forecasts with C76's positions and 16 fresh
distractors. Reserve **56 of the 64** withheld vectors entirely
from all continuation streams. Evaluate on eight fresh scenes per
reserved vector (448 total) and eight per familiar vector (512).
Balance both raw orientations. Probes never teach either layer.
Record both calls per prediction and charge the shared lower reads,
metadata comparisons, updates and persistent route state separately.

Measure before continuation, just before and after event one,
at the end of each 128-scene gap, after each subsequent event
and at 512. Count held errors, familiar errors, route changes,
live losses and the first and last repair per receiver. Accept
either correct grouping on the familiar half. Check trajectories
of the 16 initially correct as well as the 16 needing repair.

## Decision before seeing the continuation

Judge every layout separately.

1. Require Switch to recover all four incorrect routes after one
   Clean event, keep the other four, and maintain zero reserved
   errors through both gaps and the end. C76 has no approximation
   error on either fully correct path. Require zero new familiar
   mistakes live and frozen and no route changes under Quiet or
   FalseFamiliar. Record false triggers for all methods.
2. Require at least 25 percentage points fewer held errors than
   Count and Rank immediately and at the end of gap one. Require
   strictly fewer total Clean live mistakes than both, with no
   worse final held score. Report separately whether the advantage
   survives event two, the burst and the tail. A tied final score
   means no lasting advantage there.
3. Treat FalseFirst as a stress test of trusting a single bit.
   Report wrongful switches, losses while waiting and recovery.
   Do not recommend unconditional trust under unreliable reports
   if it harms the initially correct receivers. Prefer Confirm in
   that setting only if it reduces wrong switches on FalseFirst,
   makes no more FalseFirst live errors, keeps familiar scores and
   reaches the same final recovery on all layouts. Price its clean delay.

Stop for archive drift, changed frozen components, withheld exposure,
unmatched prediction counts, a failed audit or a failed repeat.
CPU only. Keep the closed exam sealed. Continue to label the
lower and upper tasks as separately supervised.
