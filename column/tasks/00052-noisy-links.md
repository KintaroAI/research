# 00052 · Can background correction keep a weak input connected?

**28 December 2026** · [C61](../00061-noisy-links/README.md) · [C34](../00034-four-links/README.md)

C34 left just enough places for two originals and two copies. Both
rankings kept all four on every visible list. Test whether correcting
for background activity protects an input that competes with strong
rhythm decoys, and whether this actually saves predictions.

## One change

During discovery (scenes 1–128) flip each even-indexed original in the
eight-source ring independently, once per source per scene. Show its
copy the **same** flipped bit. Every adjacent AND then has one weak
input, with just one population visible to every receiver. Use an
independent Python Random stream seeded by `C61-observation-{seed}`,
drawing integers from 0 through 7 in scene then logical source order
(0, 2, 4, 6). Flip below 0, 1, 2 or 4. Share draws across doses, methods,
visibility and feedback. From 129 onward the observation error vanishes.
Keep every target computed from the clean originals. The hidden version
uses separate inaccessible originals with the same rhythm as in C34.

Primary flip probability **1/4**. In a balanced mixture of phases the
clean input's pooled covariance with AND is 5/32, versus 15/128 for
a decoy. Independent flips of probability p scale the former by 1−2p.
At 1/8 the two coincide in the population. At 1/4 a decoy should win
the pooled comparison while the weakened input still carries information
within each phase. The actual phase must be estimated. Use **0** as
a replication, **1/8** for the crossing and **1/2** for complete loss
of that signal. Only 1/4 decides the claim.

Repeat seeds 3201 and 3202 and add 6101 and 6102. Use the original C34
layouts, 24 senders, report schedule (clean or six flips per receiver),
explicit lower-ID tiebreak, single wiring decision and four places.
Score before update. Each receiver gets only the observed population
and its own correctness bit after prediction. No true roles, clean
inputs behind the noise, probe answers or switch cues enter the model.
Through 384 the copies match. At 385 copies start drawing independently.
Score through 640. Freeze and test at 384 and 640 with aligned or
independent copies and with or without rhythm, using C34 open probes.

Compare Adjusted (association within observed activity bands, excluding
the sender) and Raw (pooled). Include Fixed random lists, Shuffled
Adjusted lists with the same sender degrees and Open unrestricted pairs.
All five spend two pair checks per receiver per scene and compute both
scores. Wide skips the sorter and checks 28 pairs through 128, then two.
Count messages, sorting, CPU, acquisition and lifetime errors, aliases,
stable recovery, ties, hypothetical refusals and majority substitution.
Score all answers without refusal or substitution. Show hidden separately.

## Decision and stop

For each comparator separately, require strictly fewer Adjusted errors on
**each** visible seed and feedback setting at 1/4 on all three C34 measures.
Count live errors after separation (385–640), errors on the same steps
where both votes are strict (entries neither tied nor unseen), and final
frozen errors with independent copies and fair inputs. Ties miss the gate.

For a claim that background correction saves predictions by protecting
connections, also require all of the following against Raw at 1/4.

- Adjusted keeps both original IDs more often overall and never less often
  in any seed and feedback setting.
- In a clear rescue, Raw keeps the strong original and its copy plus two
  rhythm decoys that strictly outscore the weak input and its copy.
  Adjusted keeps all four useful senders with a strict gap over fifth.
  Require at least one such rescue per seed across the two report settings.
  Count weaker displacements and ties separately. A split between a weak
  original and its identical copy decided by ID cannot establish rescue.
- On these clearly rescued lists pooled together, Adjusted makes fewer
  live and fewer final independent fair errors. Report the remainder too.

If no strict displacements occur, the mechanism remains untested. If the
claims diverge, report each separately. A smaller decoy count alone does
not qualify. No tuning or replacement of the primary dose. Stop on any
drift in C34's archived zero-noise cases, trial generation, matched
preselection histories, budgets or scoring. Rebuild from raw evidence
independently, reproduce in a fresh directory and stop after this comparison.
CPU only. Leave the closed exam sealed.
