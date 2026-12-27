# 00017 · Is time enough to make a small branch competitive?

**2026-12-27** · [F00030](../00030-time-or-size/README.md)

If no small F00028 candidate passes, select its lowest standalone story BPB and use 4,096,
8,192, 16,384 and at most 32,768 cumulative story updates to test whether learning more
can close the gap. Compare with the restarted F00027 full-copy path after the same number
of updates. Restore exact optimizer moments and steps. The F00022 shuffled training order
extends unchanged. Do not repeat any previously used target block. This remains within
one pass of the story shard. Freeze the old model and keep the existing learning rates.
Do not use this result to compare arms at different amounts of training.

Measure at each doubling before deciding whether to continue. Stop both on the first of these events.

1. Either update stream produces nonfinite values or the frozen parent changes. Mark invalid.
2. The small branch passes every F00027 quality and budget condition. Mark success.
3. Starting at 8,192, the standalone story deficit still exceeds 0.15 BPB and the deficit
   decreased by less than 0.02 BPB in the latest doubling. Mark insufficient progress.
4. Stop after 32,768, regardless.

Verify restart against an uninterrupted step. Recompute probes and the mixed-stream scores for all
completed milestones. Display both the story deficit and the old score. A negative result speaks to
the same optimizer and architecture. This screen cannot rule out gains from new learning rates or a
different distribution of the extra parameters.
