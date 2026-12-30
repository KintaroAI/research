# F411 · Practice two earlier formats in one update

[F396](../00396-subword-stableforecast/README.md) preserved an
earlier archive while learning forecasts at two scales. In the
first provisional arm of [F403](../00403-subword-generations/README.md)
the next update preserved 1,935 messages in the latest archive but
only 1,757 of the first 2,048, down from 1,920. Test protection of
both old formats with a fixed number of exercises.

## One root per example

Wait for F403 verification. Reuse its complete training and evaluation
schedule, generation one starting checkpoint and single-writer results.
The only new arm is **Pair**. Every minibatch trains on 16 current
128-subword windows as in F403. For the first eight windows let
the original F354 writer supply practice messages. Use F396 Practice
for the last eight windows. The assignment depends only on position
in a randomly ordered batch. No text from either archive is replayed.
Each writer sees 16 altered 64-ID spans. Concatenate the resulting
roots in order and use one reader with F403's extra 0.25 loss.
Storage grows by one frozen tree over Latest. Smaller batches can
affect the kernels and the compute budget even with equal counts.

Train 12,288 updates on GPU 0 with the same validation stops, heads,
EMA teacher, two-level prediction objective and clipping. Compare
old, intermediate and newly written roots on F403's 2,048 records
and all four ordering scores. No version label, router or domain
change. This addresses the difference between preserving one version
and maintaining several successive versions of the same format.

## Decision

Require the full F403 screen. All three complete-message rates must
reach 85%. Ordering four touching pieces must reach 45% for 16 IDs
and 40% for 32. Each old archive and touching order rate must stay
within five points of generation one including paired lower bounds.
Additionally require Pair to improve the oldest archive over Latest
by at least five points with positive lower bound. Require the middle
archive to stay within two points of Latest with lower bound above
−2 points. Report comparison to First by the same measures and
losses of previously correct records. Paired intervals use F403's
5,000 draws and seeds. A point miss or early stop is negative.
A bound miss alone is inconclusive.

Check both earlier versions, message identity, training and rate
fingerprints and F403 reference results. Verify the half assignments
and independence on altered training rows. Test the old loss against
a separate read of both sets of roots. Check gradients and the frozen
sources. Re-evaluate the checkpoint in a new process and recount the
archives, ordering and comparisons on CPU. Stop on failed verification,
failed setup or the end of the campaign. No new panel selection.
