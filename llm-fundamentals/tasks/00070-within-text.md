# 00070 · Can a broken word look like a change of source?

**2026-12-27** · [F00083](../00083-within-text/README.md)

[F00079](../00079-word-boundaries/README.md) found that Age beat Carry
when interleaving Shakespeare and stories at fixed character offsets.
The advantage reversed at word boundaries. Would it also appear when
we jump back and forth inside one source?

## Hold the incoming passages fixed

Use the same chronological open F00033 probes and endpoints as F00079.
S is Shakespeare, G is GPT-4 TinyStories and H is GPT-3.5 TinyStories.
Retain through the last space in each 65,536-character slice. Split
each trimmed text into two disjoint halves, 0 and 1, cutting immediately
after the space nearest offset 32,768. Measure distance to the resulting
offset and prefer the earlier cut on ties. Use this rule for all word
cuts. Do not add or delete any characters after trimming.

For each half independently, make 32,768 / width visits at nominal
widths 32 and 256. Fixed uses interior offsets at exact multiples of
width from the half's start. Words moves each to the nearest position
after a space in that half. Both end at the same half endpoint. Require
every visit to have at least eight characters, every Words join to be
a space then letter and both original halves to be exactly recoverable.

- **Within** alternates S0 with S1 and G0 with G1. Start with half 0
  once and half 1 once, keeping each half in chronological order.
- **Across** pairs S0 with G1 and G0 with S1, again starting once
  with each half index. At a given width, rule and starting index,
  pool the two Within streams and separately pool the two Across
  streams by character count. Require the same incoming half and
  offset for every scored target in these pools, including the
  first eight after each join and the later positions separately.
  Only the pairing changes. Report realized visit lengths and rates.
- Run each intact passage in order and match F00079's Solo traces.
  Repeat Within on H and Across on S0/H1 and H0/S1 as transfer
  diagnostics. Reuse the identical S streams. H never trained the
  packed trees. No closed exam, training or tuning.

Use F00076's packed Detected1 and Detected2, F00077's unchanged
Carry, Age and Equal and a single **1/256** switch probability.
Keep the same 3,883,640-byte ceiling. Warm up on eight characters once
per stream. Predict before each answer, with no source, half, boundary,
duration or reset hints. Gold labels enter evaluation alone.

## Decisions before scoring

Use Carry loss minus Age loss in bits per character. Positive favors
Age. Report overall savings, both component streams, the first eight
and later positions after each join. Exclude the initial visit from
both post-join groups. Include Equal for context. Show mean savings
on the first character, short-history weight before the second and
the share of first-eight savings at joins splitting a word in either
original half. Use the original documents to classify the cuts.

1. A **fixed-cut benefit** requires at least +0.02 overall at 32 and
   +0.05 in the first eight at both widths. Apply these thresholds
   independently to each starting index for the two pooled conditions
   and to each individual Within source. Require both starts.
2. **Sensitive to word boundaries** means Words retains less than
   half of the positive Fixed saving overall at 32 and in the first
   eight at both widths, in both starts. A nonpositive Fixed reference
   makes that comparison inconclusive. Report signed differences.
3. If both pooled Across and Within pass both checks, the phenomenon
   occurs without changing sources. Claim consistency across the two
   primary sources only if each Within source passes individually.
   Call the size comparable only if pooled Within also retains at
   least half the pooled Across Fixed saving on every required measure.
   A mixed result warrants a narrower claim. A failed Across control
   blocks generalizing from F00079. H never affects the verdict.

Complete all conditions on quality failures. These are open passages
and reused halves. A single corpus can contain many topics and writers.
No result identifies how a learned router would respond to natural
topic changes.

## Verification

Use CPU only, at most three threads. Check the published inputs,
exact F00079 Solo parity and byte recovery. Reproduce scores, traces,
group counts and decisions exactly. Independently rebuild cuts and the
pool matching, verify packed likelihoods and compare with a full
double-precision 18-state calculation at every target. Require error
below 0.0001 bits and identical decisions. Mutate target and future
symbols to test prefix causality. Stop on failed checks or nonfinite
values. Archive traces, results, audit, offline viewer and hashes.
