# 00033 · Learn where to split a stream of moves

**27 December 2026** · [C42](../00042-learned-cuts/README.md) · [C41](../00041-shifted-cuts/README.md)

C41 broke all original cuts. The learner recovered just one of twelve
cue cases. C40's partially aligned control eventually reached the ceiling.
Can recurring pieces recover boundaries and speed up discovery without a
dictionary of the four operations?

## Two matched searches

Use C41's two open archives on CPU. Expand to the same raw A/B moves.
The parser knows that each trial consists of six pieces of two or three
moves. Withhold the original four spellings, all prior cuts, tile data,
cue, target, trial outcomes and future inputs. Use a fresh neutral code
D through O in length then lexical order for all twelve possible pieces.
Each path gets one parse per arm shared by the six cues.

- **Learned** starts with one count per possible piece. Score a parse by
  multiplying the six piece counts from earlier paths. With six calls
  the probability normalization is common. Use dynamic programming to
  find a maximum. After choosing, use a forward and backward pass to add
  each piece's expected number of uses across all legal parses weighted
  by that same product. Round each increment to the nearest 1/65536 of
  a count, halves up. Never revise earlier cuts. No reward enters this update.
- **Uniform** gives every piece the same weight in the maximum search.
  Compute identical frequency updates in shadow to match the budget.
  Both searches visit the same legal edges. Draw uniformly among tied
  maxima ordered by length sequence, shortest first. Share one random
  integer per trial from Python Random(4200 + seed) in trial order.
  Reduce a draw from range(lcm(1..20)) modulo the number of best parses.
  There are at most 20. Uniform therefore samples all legal parses fairly.

Compile new maps only from frozen primitive links. Use C40's Pearson
rule on all 21 windows with equal effects and token counts pooled.
Use uncached window composition and the same candidate update budget
in both arms. Count search edges, updates, windows and calls. Carry
forward C41's exact controls and check them again. No new simulator queries.

## Checks and decision

At 64, 256, 640 and 1,280 trials per cue report interior cuts correct,
whole parses correct, surviving hidden spans at original width, correct
effects and correct effects with original token count. Separate forced
lengths (12 or 18 moves), repeats and first presentations. The primary
segmentation test requires a higher exact parse rate than Uniform on
first appearances with more than one legal split, in both seeds at
1,280. Exclude neither forced nor repeated cases from downstream learning.

Since C40's grouped arms tied at the end, test early use separately.
Require at least one more correct effect on each seed by 256, where
C40's original and shuffled cuts differed, and no loss at the endpoint.
At 1,280 require matching the original 4,608/4,608 for full recovery.
A final lead over Uniform requires at least one cue (384 transfers)
in each seed. Otherwise call that advantage inconclusive. Report ties,
half turns, single-token choices, frozen isolated and transfer answers,
intermediate boards and donor swaps as in C41. Include both earlier
ungrouped and shifted results for context.

Stop on history mismatch, leakage, unequal search or window budgets,
or control drift. Check the dynamic program against enumeration. Stop
after the two arms on both original streams. No tuning or closed exam.
