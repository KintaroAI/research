# 00034 · Can a cut in the input change which memory wins?

**2026-12-27** · [F00047](../00047-unbroken-passages/README.md)

[F00046](../00046-endings-in-context/README.md) found a difference between
the positions at joins and those inside uninterrupted text. Separating
positions after scoring might select easier examples. Change the amount
of artificial cutting and score the **entire** stream each time.

## Preserve the schedule, remove one kind of cut at a time

Use the F00046 frozen Pair (two neural banks), Hybrid (cumulative counts
and final neural bank) and the same four reference scores. Keep the
eight-character history at every switch. Keep the exact same source, target
count and assigned visit for each time step across conditions. Each source
contributes the same 65,536 characters, dropping its first probe character
as in F00033. Use neither source identity nor boundaries when predicting.

1. **Both cuts.** Reproduce all F00046 arrays and scores on the original
   stream, shuffled 128-character chunks and randomly ordered visits.
2. **Chunk cuts.** Keep each source's shuffled text. On each visit take
   the next characters of that source in order. This removes gaps between
   successive visits to the same source. Preserve every real switch.
3. **Ordered.** Feed characters from each original probe in order, still
   following the same visits. Every gap within a run of the same source
   due to the test generator is gone. Native text boundaries and the
   existing preprocessing of each probe remain.

Report the fraction of nine-character windows spanning a cut, the mean
loss inside and across those cuts for each predictor, and the contribution
of each group to Hybrid minus Pair. Label these groups after prediction.
The two initializations of the visit schedule mirror the same material.
The first eight characters supply context only, so a few scored targets
can vary between conditions.

## Test and stopping

Keep F00046's minimum improvement of 0.02 bits per character for Pair over
Hybrid in each of the two long (512) orders. To support sensitivity to
artificial cutting require this in Ordered and require an improvement
of at least 0.015 in the margin from Both cuts to Ordered in each order.
Report both intermediate margins. Skip 64-character stress tests if
the margin fails to increase at all in both long orders. Stop on any
data mismatch, wrong source schedule, preexisting score discrepancy,
or nonfinite result. Rerun every included condition and compare traces.
Keep the original F00046 decision. These conditions reuse open data after
inspecting the first scores, so treat them as a targeted diagnostic.
