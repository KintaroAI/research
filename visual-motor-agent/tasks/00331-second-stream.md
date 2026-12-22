# Task 00331 · Try the same pause on a second recording

Lock the 32-choice rule of [task 00330](00330-steady.md) before seeing its late test scores. Test a second sequence with different boards, motion, starting phases and changes. Use the original A-first 48,000-frame recording at seed 321 from [task 00321](00321-unbroken.md) with its independently audited Provisional trace from [task 00323](00323-probation.md). This recording was used to design the routing policy. Its weights have never been trained with this pause in these experiments. Do not count it as an unseen test of the router.

## Replication

Repeat **All** and **Steady** on the second recording from the same vm-00241 weights, private state and clocks, with frozen vm-00222 vision. Keep the same writer and lookup decisions in both. All updates on each completed example from tick 38 through 48,000. Steady skips a write if a different writer appears in the previous 31 proposals. Neither method sees the boundaries. Never skip the routing observation, never replay. No change to rates, slot capacity, switch policy, threshold, delay or tests. Use the RTX 3090 for both arms. The first comparison used an RTX 4090. Compare paired policies within each recording.

Test joint, D and food at 0, 500, 3k, 6k, 12k, 24k, 36k and 48k plus all other standard Open measures and forced and suffix controls. Keep the 1k optimizer check. Report whether the same 60%, 80% and 45% targets hold together at each of the last three checks. Require Steady to pass all three and improve mean D over All by two points on this recording. To call the result replicated require this on both recordings. A second matched-random control is outside this paired replication. Report skipped changes and pure examples, and any opposing outcomes. No retuning, no closed exam.

Bind the earlier input hashes, reconstruct the routing sums per checkpoint, compare the masks and first divergence, check every clock and idle state, replay the opening through tick 1,000 and independently recount the scores. Stop for invalid input, output, model state or audit.
