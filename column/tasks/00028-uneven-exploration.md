# 00028 · Can success identify operations without balanced practice?

**27 December 2026** · [C37](../00037-uneven-exploration/README.md)
· [C36](../00036-discover-groups/README.md)

C36 made every placement equally frequent for each string. This guarantees
that the target window count maximizes correlation with success at the
endpoint. Change only the sampling schedule. Do the same computations
survive random coverage? Does pooling help early, before coverage fills in?

## Matched comparison

Use both C36 archives unchanged for layouts, order of layouts, cue assignments,
buttons and frozen links. For each seed draw 1,280 six-action paths uniformly
with replacement, shared by the four cues. Use Python Random with seed
3700 + original seed. Independently draw hidden starts with replacement per
cue, using seeds 37000 + 10 × original seed + cue index (u,v,w,q).
Recompute the bit from the final button after predicting. Only the path,
cue and bit reach the learner. Shuffle bits offline per cue with the same
placement seed plus 1000 for the negative control. No scoring updates on
the 192 return tiles. Keep C36 anchors and comparisons, including isolated
and transferred maps, interventions, equal calls, ties and scoring units.
Use CPU and open evidence only.

## Decision and stop

Require Pooled to recover the effect and length with a unique top choice
for all four cues per seed by 1,280, with all isolated and transferred grids,
buttons and donor replacements exact. It must beat Pairs, Shuffled and
Constant per seed on transfer. Credit a final pooling advantage separately
only if Pooled beats Separate on both seeds. C36 first showed an advantage
in both seeds at 256 and retained it at 640. Require strictly more correct
effects and lengths than Separate at both points on both seeds to confirm
that early finding. Log 64 as well. Count recovered effects separately
from length and path spelling. Report distinct paths, placement coverage,
skew and candidate storage. The finite path space may fill despite replacement.
Stop on data or control failures. No additional seeds or schedule changes.
