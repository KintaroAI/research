# 00061 · Which local history delays a new XOR rule?

**28 December 2026** · [C70](../00070-rule-reset/README.md) · [C69](../00069-supported-pairs/README.md)

After a silent change only 17 of 64 Support receivers learned the
new rule by 640. The other 47 never had access to its pair. The
old pair still led on 8,758 of 16,384 predictions. Does recovery
need more practice alone, new sender evidence or new pair votes?

## Factorial test

Extend C69's independent fair draws in sequence through 1,024.
Reuse the earlier seeds 6501, 6502, 6601, 6602, 6801, 6802 and
the C69 fresh block 6901 and 6902. All layouts have now appeared
before. The extension scenes are new. Keep Static, Hidden and
Changed. Only Changed rotates each receiver's two target positions
by one at scene 385. No change cue. Clean feedback only. Same
open fair probes of 256 examples per seed. Check Support against
C69 up to and including the state before revising at 640.

Apply C69 Support in all arms. Predict with the leader and check
one challenger per receiver per scene. At 128 select four senders
by adjusted evidence. Reconsider every 128 scenes through 896,
reserving the leader's two positions only with complete consistent
support. Preserve surviving pairs and clear entrants. Accumulate
sender evidence through 896, discarding it after the last revision.

The first time the **current leader** with at least 32 checks,
all four patterns seen and zero conflicts with a two-input rule
mispredicts, log a local alarm. This requires only its pre-feedback
counts and the correctness bit. One alarm per receiver from scene
one, no scheduled reset. A new rule can contradict a trusted old
one within a few scenes. The 32 checks guard against short lucky
fits. Compare these responses on identical histories up to the alarm.

- **Support** logs only.
- **Senders** clears this receiver's association counts, if active.
- **Votes** clears the histories of all its current pairs, including
  priorities, reserve, age, votes and conflict status.
- **Both** clears both.

Preserve the sender list until the next scheduled revision. Keep the
two just-checked pair identities and teach them the current report
once after any reset. Include that report in active sender counts.
Preserve the historical majority used only for fallback diagnostics.
Resetting votes can affect the next protection decision. Check
changes in actual lists and access, including when comparing Votes
with Support. Count update calls, sorts, alarms, resets, memory
and training CPU.

## Decision and audit

Primary metrics are live errors from 385–1,024 and frozen errors
on the new rule after 1,024. Break out live 385–640 and 641–1,024.
Compare frozen predictions before and after each revision on the
original probe and from 384 on the rotated probe. Count access,
time to sustained exact use, stale forecasts, errors on conflicting
answers, common strict votes, fallback effects, and paired corrections
and losses. Split triggered and missed receivers as diagnostics.

1. Compare Support at 640 and 1,024. Reaching at least half of
   each block on the new rule by 1,024 meets C69's absolute
   recovery threshold with extra practice alone.
2. Prefer a reset to Support only if it has fewer Changed live
   and final errors in both blocks, fewer live errors on common
   strict votes, at least half exact at the end and no fewer
   final exact leaders than Support in each block. Require zero
   alarms before the change or on Static and Hidden. Report
   individual regressions and whether any alarms were missed.
3. Attribute a gain to clearing sender evidence if Senders beats
   Support and Both beats Votes on live and final errors in both
   blocks, with more new pairs accessible at 640 or 1,024 for
   both contrasts in each block. Apply the same error comparisons
   for Votes versus Support and Both versus Senders to credit
   clearing pair votes. An early-only effect, tie or reversal
   leaves a lasting benefit unresolved. Prefer a single reset over
   Both unless Both beats each on both errors in both blocks.

CPU only. Stop on archive drift, disagreement in independent
reconstruction or a failed repeat. Use no extra seeds or changes
to the alarm threshold. Repeat with matching evidence, summary and
offline viewer. Report limitations on noisy feedback and unobserved
changes.
