# 00058 · Does a lasting change warrant an alarm?

**2026-12-27** · [F00071](../00071-persistent-change/README.md)

[F00069](../00069-broad-change/README.md) measured distribution changes
on a rolling 64-excerpt window with a separate reference over all older
excerpts. Its false crossings lasted at most 15 consecutive rows while
the real shifts produced 77–85. Test **one change**. Require a continuous
crossing for half a window. Those earlier ordered cases motivated the
choice and count only as development data.

## No backdating

Reuse F00069's exact All and Broad scores, online counts, calibration over
rows 513–1,024, thresholds and update order. For each rule separately,
increment a counter on each eligible score **strictly above** its frozen
threshold. Reset the counter to zero on any other eligible score. Latch
the first alarm **at the end of the 32nd consecutive crossing**. The
earliest possible alarm is row 1,056. No retuning.

The CPU detector accepts one 129-byte ASCII excerpt with 128 targets
at a time. It exposes one chosen rule's first confirmed absolute update
number or None. No labels, change timing, hindsight, resets, raw-text
storage or neural training. In a future training trial the first 32
crossings have already been observed at alarm time. Only later inputs
may be directed by this decision. Continue scoring for diagnostics here.

## Cases and decisions

S means Shakespeare and G means GPT-4 TinyStories. Check S → G and
G → S, plus S-only and G-only controls, for every opened order. Each
switch requires silence through row 6,144 and a first confirmation on
new rows 1–128, counting the full delay through confirmation. Each
control requires silence throughout. Report if a confirmed streak
began before the change. Require **all 32 rows of the first confirming
streak to follow the change** to qualify for a training trial.

1. Replay all four F00069 ordered cases. Check exact score identity and
   instant crossing times. Stop if neither rule passes these four.
2. Run every order below in full, even if a case fails. Keep the two
   rules separate. Compare with the corresponding first single crossing
   as a diagnostic. The 32 consecutive scores share inputs.

   - **Shifted document order.** Use fresh calibration and continuation
     material. Take training rows 1,025–7,168 of the initial source,
     followed by 7,169–7,296 of the other source. For each negative
     control use rows 1,025–7,296 of one source in order. The prefix
     overlaps earlier studies. The final 128 of each source are beyond
     the previous training slice. Draw the extended text from the same
     F00033 normalized training partitions, before its Shakespeare split
     and in its GPT-4 rows of data03. Keep the original 128-byte stride.
     Verify the original slice and the new hashes. No open probes.
   - **Shuffles.** Use F00069's previously unopened S seeds 2701, 2811
     and 2841, plus new seeds 2901 and 2911. Use the next seed for G.
     Each permutation covers all 6,144 original training rows once.
     Switch to the first 128 shuffled rows of the other source. For each
     same-source control move positions 3,009–3,136 to the end of that
     source's order, as in F00069. Check archived orders where available.

A rule must pass every case from both stages to qualify. If both do,
prefer the simpler All rule. If neither does, do not propose a neural
trial against this gate. Success supports testing the trigger on these
streams. It cannot establish a benefit to recruiting a model, recognizing
return visits, or handling changes within the warmup.

## Verification

CPU only, up to three threads. Test synthetic streaks, ties, clocks and
prefix invariance. Repeat the entire run exactly. Independently rebuild
all scores from cumulative counts and conditional entropies, reconstruct
runs and first confirmations from the traces and require identical
crossings, alarm times and decisions. Require absolute score errors below
1e-7. Stop on discrepancies. Report memory, longest false streak, delays,
misses, control behavior and whether a rule qualifies. Preserve the full
trajectories, verification, interactive viewer and checksums.
