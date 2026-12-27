# 00075 · Should a predictor forget recent letters but keep its tree?

**2026-12-27** · [F00088](../00088-context-reset/README.md)

In [F00083](../00083-within-text/README.md), Age helped immediately
after a jump within one source at fixed character offsets. Later in
those visits it hurt. At whole words it also lost to Carry across
sources. Age ties two decisions together. A change of tree always
drops the recent context and dropping context always changes trees.
Can separating them improve prediction on intact words?

## One change to the filter

Use F00083's archived inputs, F00076's packed Detected pair and
F00077's 18 states for tree and visible history length, zero to eight.
Keep Carry, Age and Equal as frozen references. Carry supplies eight
characters on every step. Age resets to zero history on a switch.
Equal always mixes the two full histories equally.

**Separate** starts with equal weight on both full histories. After
each answer update the state probabilities by its likelihood.
From each state independently allow a tree switch with probability
h = 1/256 and a history reset with probability h. On a reset the
next prediction uses zero old characters. Otherwise advance one
character up to eight, even if the tree changes. Sum the predictions
over all paths before observing the answer. There is no hard choice.

Both Age and Separate therefore have the same prior tree-switch
probability as Carry and the same prior reset probability as each
other. Their joint probability of switching and resetting changes
from h to h². The chance of either event rises from h to 2h − h².
Report this distinction and observed changes of the higher-weight
tree per thousand forecasts, using priors and breaking ties toward
tree one. No rate tuning.

As in Age, keep only 16 float32 values after observing an answer,
the two trees' masses at the eight advanced lengths. Normalize on
read, mix across trees at each length and then allocate the reset
mass for each tree. Verify the same 3,883,640-byte limit including
the packed trees. Code, input symbols, workspace and audit traces
remain separate. No new models or training.

## Comparisons and decisions

Use all 59 F00083 streams without modification. Warm up on eight
characters once per stream. Labels, timing, half identity and cuts
cannot enter forecasts. Use the original per-character pools,
starting orders, Fixed and Words rules and nominal widths 32 and
256. Report overall and individual stream costs, first eight and later
positions after a join, first-character savings and short-history
weight before the second. All savings are reference minus Separate
in bits per character. Use unrounded values.

1. **Primary benefit.** On S/G Across Words at 32, require at least
   0.02 saved against Age and 0.005 against Carry in each starting
   order. Regaining lost ground against Age alone does not establish
   a benefit over full history.
2. **Protection.** For both starts and widths on S/G Within and
   Across Words, allow at most 0.005 extra against either Carry or
   Age in each pool and at most 0.01 extra on any component stream.
   On uninterrupted S and G allow at most 0.005 extra against either
   reference on each text. Both benefit and protection are required
   for a primary pass. Report each separately.
3. **Mechanism check only.** On S/G Within Fixed at 32, require
   at least 0.02 saved against Age overall and at least 0.02 saved
   against Age after the first eight, preserving a first-eight
   saving of at least 0.05 against Carry, both starts. Report the
   paired Across cost of that change. This check cannot rescue a
   failed primary result. H is a transfer diagnostic only.

Use only the open passages. Complete all quality comparisons without
retuning. These synthetic cuts change the task and the same passages
contribute to several conditions. No preference for a more complex
rule based solely on rescuing broken words.

## Verification

CPU only, up to three threads. Verify parent and input hashes and
exact F00083 control costs, priors, join traces and target matching.
Test short paths exhaustively. Check priors, normalization, causal
prefixes under target and future mutation, and independent packed
lookups. Compare all scores and priors against a full double-precision
transition calculation. Require maximum error below 0.0001 and
identical decisions. Stop on any failed check or nonfinite result.
Repeat the evaluation, verify all traces and archive results, audit,
offline viewer and checksums.
