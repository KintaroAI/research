# 00066 · Does a shorter history help at whole words?

**2026-12-27** · [F00079](../00079-word-boundaries/README.md)

[F00077](../00077-hidden-context/README.md) compared carrying eight
characters with allowing a switch to shorten that history. Fixed
character cuts can join two fragments into a new word or double a space.
Would the advantage survive switching only between words?

## Freeze the forecasts

Use [F00076](../00076-split-trees/README.md)'s packed Detected1 and
Detected2 and F00077's original code, state layout and **1/256**
switch probability. Carry always uses depth eight. Age marginalizes
over tree and history length. Equal mixes the two full-depth forecasts
equally. Mix before observing the target. Only afterwards can the
observed likelihood affect the following prior. No training, tree
changes, rate search, supplied labels, switch flags, new markers or
visit lengths. Charge the same first eight observed characters as
warmup once, including on single texts. Keep the 3,883,640-byte limit.

## One change to the stream

First reproduce F00077's exact four chronological S and G streams,
with 65,536 characters per source. Check the raw hashes and primary
losses, priors and Age traces. S is Shakespeare and G is GPT-4
TinyStories. All three open passages start and end their 65,536-character
slices with letters. Keeping both trailing fragments would force an
incomplete word at the last join. Use the following common endpoints
in the paired comparison. This choice uses whitespace only.

- Stop each passage at the last space in the slice, retaining that
  space. This removes 2 characters from S, 1 from G and 3 from H, the
  GPT-3.5 TinyStories open passage. No other edits or removals.
- For nominal widths **32** and **256**, each source contributes
  65,536 / width visits. Alternate one visit of each source in order,
  starting once with each. In **Fixed**, cut each source at multiples
  of the width, shortening only its last visit. In **Words**, move
  each internal cut independently to the closest offset after a space
  in that same source. Resolve ties toward the earlier offset. Require
  strictly increasing cuts, at least eight characters per visit, every
  join space then letter, and exact byte recovery of both passages.
  The initial visit may end at a different character in Words. Visit
  counts, total lengths and overall switch rates must match between
  conditions. Report realized lengths, switches per thousand forecasts
  and the size of cut movements.
- Predict the same trimmed S, G and H each alone in chronological
  order. Also repeat Fixed and Words replacing G with H, both starts
  and widths. H was absent from the packed trees' training. These are
  transfer diagnostics, with no impact on the primary S/G verdict.
  Use only the open F00033 passages and frozen models. No closed exam.

## Decisions before scoring

Use bits per character. Positive saving means reference loss minus Age
loss. Count actual source changes only for evaluation. Report overall,
per-source, first eight targets following a change, and all later
targets, excluding the initial visit from both post-switch groups.

1. Apply F00077's primary criteria to S/G **Words** in each starting
   order. At width 32, require Age to save at least 0.02 against both
   Carry and Equal. At 256 it may cost at most 0.005 extra against
   Carry. Require at most 0.01 extra against Carry on either source
   at each width. Also require at most 0.005 extra against Carry on
   each unswitched S and G. Report the original first-eight explanation
   gate separately, at least 0.05 saved against Carry on all four.
2. To test whether most of the gain survives, require Words to retain
   at least half the matched Fixed saving against Carry on the first
   eight in each S/G stream and on the full short streams. If **both**
   short starting orders lose more than half on **both** measures,
   describe most of the short benefit as sensitive to the cut rule.
   Other partial outcomes are mixed. Use absolute savings and flag any
   nonpositive Fixed baseline as inconclusive for that comparison.
3. For attribution, classify every Fixed join by the two adjacent
   characters, distinguishing two letters, two spaces, space then letter
   and letter then space. Report counts and first-eight savings and
   contributions by class. Moving cuts also changes visit lengths and
   the targets following each join. These comparisons cannot isolate
   the causal effect of a single seam type. Give the same summaries
   on S/H without retuning. Complete all cases on quality failures.

## Verification

Run on CPU only, at most three threads. Check the archives, tree bytes,
recovered passages and resets. Reproduce all scores, decisions and
traces exactly. Independently rebuild the joins, labels and age groups.
Check tree likelihoods from packed records and Carry and Age scores
against a full double-precision 18-state calculation. Require error
below 0.0001 bits on each target and identical decisions. Test causal
prefix behavior under future mutation. Stop on a mismatch, normalization
failure or nonfinite values. Archive scores, traces, an offline viewer,
verification and hashes.
