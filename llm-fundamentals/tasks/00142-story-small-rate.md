# F154 · Sustaining TinyStories training after late collapse

**29 December 2026, 07:26 UTC.** [F146](../00146-story-depth/README.md)
collapsed early at 0.0015. The much lower 0.0003 peak in
[F149](../00149-story-rate/README.md) kept Dense start 1461
healthy at 50k (0.754 validation bits/byte), then collapsed by
70k (3.740). The first pair is still running. It cannot pass its
registered stability rule. This plan is prospective for fresh fits.

## Change the size of every update

Keep the same 1,000-step linear ramp, constant rate through 70,000,
then cosine to one tenth of the peak. Multiply the schedule by
**0.4**, using peak 0.00012 and minimum 0.000012. Compute in FP64
before converting to FP32. The new schedule sums to about 10.32.
The old schedule had already summed to 14.85 at 50k. The sum is
a conservative heuristic. Adam's actual parameter changes depend on
gradients and optimizer state. There is no proven stability bound.

Reuse the entire [F149 comparison](00137-story-rate.md) except
for the schedule, corresponding rate qualification and the time
cutoff below. Keep the same architecture, optimizer, data splits,
draws, starts, order, clock protocol, story prompts, controls and
decision rules. See [F146](00134-story-depth.md) for details.
Run on the 4090. No closed tests. Check data against F149, including
each 2,048-byte row, the 800,000-row permutations and all six model
initializations. Requalify graph updates for each reader at actual
rates. Check every rate against a second calculation. Confirm that
F149 Dense start 1461 failed the exact collapse criterion before
trying the next rate. The 20k stability controls in F148 only
qualified the previous schedule through 20k. We no longer use them
to predict stability on a 100k fit.

## Decision and limits

Require both primary starts to stay at or below 1.5 on final validation
and report and avoid any recorded regression of 0.50 or greater
from a best validation at or below 1.5.
Stop on a failed setup, nonfinite values or failure
of the 10k bigram control. Stop after an unstable pair. Require
Cross within +0.05 bits per byte of Dense at 100k updates and again
at the latest jointly eligible minute through six. Report both
starts separately and the conditional paired intervals. Measure
actual wall seconds and memory. Include and inspect every original
prompt with no rerolls. Use common-clock snapshots before decay.
Report speed and quality separately.

If both primary starts are stable, include paired Exact, Tree,
Local and Small in order. Only start control pairs projected
to finish before 11:18 UTC so there is time for verification
and the frozen F152 probe. Judge controls only when healthy.
Credit the hierarchy on natural likelihood only if Cross beats
Local on both starts and erasure worsens Cross by at least
0.005 bits/byte on each. Record any omission. This comparison
uses the same open benchmark as the failed attempts. Require
fresh evidence for a general claim.
