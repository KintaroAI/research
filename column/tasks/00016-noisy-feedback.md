# 00016 · Can a local receiver survive occasional bad feedback?

**Date** 2026-12-27

[Column 24](../00024-sparse-discovery/README.md) recovered quickly from an
early shortcut, but a single contradiction could retire a correct pair.
Compare its Challenge policy with a receiver that counts the evidence
against each possible local rule before retiring. Keep the sparse schedule
and the clean tests fixed.

## Paired streams

Use the exact [Column 24 scenes](../dev/sparse_discovery.py), seeds 0 and 1,
1,792 scenes per run. When A precedes B the target is AND of cells 1 and 2.
Otherwise it is NAND of 3 and 4. Repeat with an independent hidden bit H in
place of cell 2 in the target. There are no task IDs, retained scenes,
validation blocks, freezes or retries. Both learners give one prediction and
receive one correctness bit per scene.

Compare clean feedback with **exactly 18 flipped bits** per run, about 1%.
Draw the one-based scene numbers without replacement using
`Random(25000 + seed).sample(range(1, 1793), 18)` in a separate random stream.
Use identical positions for both methods, both input conditions and both
shortcut schedules for a given seed. Record true errors before updating.
Only the possibly flipped correctness bit is available to the learner.
All active receivers and the directional majority get the same inferred
answer. No receiver knows the positions of the flips.

## One change to the receiver

Use Column 24's Challenge allocation throughout. Consult the leader and one
rotating challenger, at most four pairs per observed bank, one symbol per
queried pair. Keep the cue ranking, spatial ranking, fallback and reverse
lexicographic ties, with E/F first and A/B last. The ceiling stays at eight
messages per scene. Dormant receivers get no evidence.

1. **Immediate** uses the original retirement rule. Retire on the first
   contradictory observation of a patch or a complete table ignoring either
   input. Require the clean runs to reproduce Column 24's decisions and
   counts.
2. **Votes** keeps zero and one counts for each of the four patch symbols.
   Use the strict majority to fill an entry. A tie, including an unseen
   patch, leaves it blank and uses the direction's majority for prediction.
   The number of filled entries and then total observations determine
   spatial priority. A completed pair requires four strict majorities with
   both inputs affecting the table. A cue direction counts as complete if
   it has any such surviving receiver.

   For each of the ten Boolean functions that depend on both inputs, count
   how many observations it contradicts using the four local count pairs.
   Let m be the smallest of these ten error counts. After n local
   observations retire the receiver permanently if
   `m >= 3 + floor(n / 32)`. This replaces both immediate retirement tests.
   It tolerates two early errors and approaches a 3.125% allowance for long
   histories. We chose this margin **knowing the planned 1% noise rate**.
   It is an engineering choice, with no estimate of the noise learned online.

If all receivers in a direction retire, use its majority and continue
updating that vote when active. If all cues are exhausted, the ordinary
tie rule still selects E/F. Record any such collapse separately. A retired
receiver cannot rejoin in either arm.

## Two gates

After 128, 512, 1,280, 1,288, 1,312, 1,408 and 1,792 updates, score a
read-only copy against the exact clean Column 24 tests. Cross all 720 marker
orders under longer gaps with all 64 visible rows and both H values when
hidden. Keep these tests out of all updates. The final success criteria
are unchanged. Require A/B alone to retain a viable direction, one correct
complete pair with no alternatives and 100% in every visible direction,
and no survivor with exactly 75% in hidden A-first. Enforce both budgets.

1. On the original stream E/F agrees with A/B with probability 7/8 for
   1,280 scenes. The last 512 orders are uniform. Run both methods under
   both feedback conditions. **Stop before the perfect shortcut unless Votes
   passes all four clean and all four noisy cases at the end.** Report
   partial results, correct-pair deaths and the first unmet criteria.
2. If admitted, repeat on Column 24's perfect shortcut, changing only the
   order of E/F where needed through scene 1,280. Require the same eight
   final passes for Votes. When E/F led after 1,280 updates also require
   recovery within 256 further scenes. Count from the shift until the
   selected cue is A/B, the selected visible pairs have the correct complete
   tables and any hidden direction is empty for all remaining updates.
   Other untested alternatives may remain during recovery. Report runs
   starting elsewhere separately.

Immediate is a comparator. Record its failures as well as any cases where
it is more efficient. Include clean and noisy true errors, time to stable
selection, time to eliminate other cues, first retirement of each true
receiver, final ambiguity, messages, switches and feedback cost. Inspect
whether counting votes delays recovery when a long-lived shortcut fails.
No changes after scoring, new seeds or extra runs. Use CPU only, verify
independently and repeat for reproducibility. Include a self-contained viewer.
