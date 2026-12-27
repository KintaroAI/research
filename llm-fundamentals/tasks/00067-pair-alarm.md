# 00067 · Can the pair's prediction errors warn when sharing might hurt?

**2026-12-27** · [F00080](../00080-pair-alarm/README.md)

The two branches in [F00068](../00068-third-text/README.md) could
share the story skill with a new source H. In
[F00074](../00074-swapped-vowels/README.md) swapping a and e throughout
the same H excerpts damaged earlier story predictions by update 512.
[F00075](../00075-transfer-alarm/README.md)'s independent input alarm
fired even on the natural continuation in one shuffle. Can the best
forecast already available to the actual pair provide a better signal?

We know the outcomes of F00068 and F00074 before choosing this diagnostic.
These are reused training trajectories. The test measures whether an
alarm would fire, without changing a weight or testing the consequences
of opening a third slot.

## Signal and history

Read only completed pre-update excerpt scores from Winner. For each
128-target excerpt, take the smaller of the Live and Saved mean losses
in bits per character. Each branch must forecast before observing its
targets. The smaller loss is available after the excerpt completes.
It cannot be used to select the current forecast. Never take a per-letter
minimum, use the routed mixture, examine the text or supply source,
order, boundary or probe information to the detector.

Start when both branch scores are first available in
[F00064](../00064-local-split/README.md). Use all 8,176 paired scores
in each of SG and GS, including the remaining 6,128 opening excerpts
and 32 return visits of 64 excerpts each. S is Shakespeare and G is
GPT-4 TinyStories. From the exact end of this history, independently
append either all 6,144 H scores from F00068 or all 512 available
swapped-H scores X from F00074. H is GPT-3.5 TinyStories. Continue
each detector without reset, even across the returns. Share the prefix
between alternatives. Never concatenate H with X.

Use the [raw alarm from F00035](../dev/memory_alarm.py) with either
its 128-excerpt reference or a 512-excerpt reference. Compare the last
four readings to the immediately preceding disjoint reference.

    limit = mean(reference) + max(0.10, 3 × population_sd(reference))
    alarm if mean(recent four) > limit

Begin only once all reference and recent values exist. Keep the first
alarm. Continue calculating crossings for diagnosis without changing
the first decision. A crossing may straddle the evaluation seam. Report
the first crossing's recent values, threshold, margin and location, the
largest margins during opening, returns and each continuation, and
the amount of data remaining. A subsequent action could only use
evidence through that completed excerpt.

## Gates for each reference length

1. **Main trajectories.** Require complete silence on all F00064
   paired rows, including all 32 visits, and throughout all of H.
   Require the first alarm on X by its 16th completed excerpt. All
   conditions apply to both SG and GS. Measure every main segment
   even if a prefix already fails. A failed prefix disqualifies
   subsequent apparent successes.
2. **Stress.** Only for a reference passing all main comparisons, require
   complete silence throughout both orders of [F00067](../00067-second-opening/README.md)
   and [F00072](../00072-ordered-split/README.md). Start fresh with
   each independent pair's first available joint scores and retain every
   subsequent row, including the 32 return visits. A false alarm
   anywhere fails that reference.

Choose 128 if both lengths pass both stages. If neither passes, do not
recommend a clock. No tuning, model calls, new training or extra streams.
Check archived traces, independently recompute the rolling evidence and
decisions, run a byte-identical repeat and provide an offline viewer.
