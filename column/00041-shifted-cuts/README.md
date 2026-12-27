# c/00041 · Moving every interior cut by one step

**Complete · 2026-12-27** · Source `c/00041` (`2f672805`) · [Plan](../tasks/00032-shifted-cuts.md) · [Learner](../dev/shifted_cuts.py) · [Reproduce](Makefile)

**Shifting all five cuts reduced transfer to 384/4,608 (8.3%).**
The same learner solved 4,608 with either the original groups or shuffled
group lengths, and 2,688 with individual moves. The shifted learner solved
one of twelve cue cases at every checkpoint. All its correct transfers
came from the same two-call half turn on seed 1.

[Interactive comparison](/home/user/data/research/column/exp_00041/001_shifted/comparison.html) · [Scores and costs](/home/user/data/research/column/exp_00041/001_shifted/summary.json) · [Trial archive](/home/user/data/research/column/exp_00041/001_shifted/evidence.json) · [Audit log](/home/user/data/research/column/exp_00041/verify.log)

The viewer opens on **seed 0, cue 5, trial 3**. The last two original
groups spell BAAB, a half turn. Moving the cuts one step right changes
the same two groups to AAB, which also reflects the tile. The feedback
is still a success because the original span determined the bit.
Use **Next success with a matching shifted effect** to see an example
where different cuts preserve the transformation.

## Why move all the cuts?

[C40](../00040-group-boundaries/README.md) randomly rearranged the six
group lengths. It preserved 37.8% of hidden spans at their original
endpoints and call count. Nearly all the winning correlation came from
those trials. Here we asked whether the same number of groups and
candidate windows could still work without any original interior cuts.

We used C40's verified open archive, including three frozen comparisons
and the underlying [C39](../00039-recursive-actions/README.md) actions
and success bits. A turns a 6×6 tile 90° clockwise, B reflects it left
to right and C reads a marked position as a button. The original calls
u, v, w and q represent sequences of two or three primitive moves.
The simulator had replaced a hidden span of two or three calls by a
target transformation. An unchanged final button earned a success bit.
Six anonymous cues pair the two lengths with A, B or the half turn AA.
Each seed has 1,280 paths, shared across cues.

- **Aligned** keeps the six learned calls. **Recut** shuffles their
  lengths within each path. **Flat** sees the 12–18 individual moves.
- **Shifted** moves all five interior cuts together, one move left or
  one move right. A random direction is drawn per path, shared across
  cues and independent of feedback. The sequence of moves stays identical.

Only Shifted learned anew. The other three histories, choices and test
outputs came directly from C40. We checked all four arms again against
the same geometry and exact rankings. Within each cue, the learner has
only the presented path, its executable maps and a final bit. It ranks
contiguous windows by the Pearson correlation of their occurrence counts
with success, including overlapping windows and zero counts. Equal
permutations with the same number of calls share a score. Ties favor
shorter, then alphabetically earlier strings. All maps stay frozen.

## Learning and transfer

Each cell counts correct effects out of six on seed 0 / seed 1.
The shifted learner recovered both the effect and the original call
count in just one case at every checkpoint. All its winners were unique
by score. All three grouped arms examined 21 windows per trial.

| Trials per cue | Aligned | Recut | Shifted | Flat |
|---:|---:|---:|---:|---:|
| 64 | 6 / 5 | 2 / 4 | 0 / 1 | 1 / 4 |
| 256 | 6 / 6 | 4 / 3 | 0 / 1 | 4 / 4 |
| 640 | 6 / 6 | 6 / 6 | 0 / 1 | 3 / 4 |
| 1,280 | 6 / 6 | 6 / 6 | 0 / 1 | 4 / 3 |

After 1,280 trials the winner g became a single callable map. We tested
g alone before C and inside guC and wgC. The latter two contexts count
as transfer. Each cue reuses 192 tiles per seed, so every correct cue
contributes 384 answers. The experiment has **384 distinct test tiles,
three target effects and two seeds**. The 4,608 answers are linked.

| History | Seed 0 / 2,304 | Seed 1 / 2,304 | Both / 4,608 | Half turns / 1,536 |
|---|---:|---:|---:|---:|
| Aligned | 2,304 | 2,304 | 4,608 | 1,536 |
| Recut | 2,304 | 2,304 | 4,608 | 1,536 |
| Shifted | 0 | 384 | 384 | 384 |
| Flat | 1,536 | 1,152 | 2,688 | 768 |

Aligned and Recut both beat Shifted by at least one cue per seed overall
and on half turns. Flat beat Shifted overall on each seed. Their half-turn
comparison was inconclusive under the planned rule because they tied on
seed 1. Shifted solved 192/2,304 isolated answers, 576/6,912 intermediate
boards and 576/6,912 intended donor answers. Replacing the output of the
first internal step always followed the donor through the selected map,
even when the selected map itself was wrong.

## What survived the shift?

All 12,800 interior cuts moved. **Zero of 15,360 hidden spans retained
both endpoints**, including zero of 2,070 successes. But two strings can
transform the board identically. At the original group indices, the
shifted window still had the target effect on 403/2,070 successes (19.5%)
and 1,566/13,290 misses (11.8%). This diagnostic uses the hidden position
after learning. The learner had to count windows at all positions.

For the 909 successes touching an outside edge, the corresponding window
gained or lost a single move. Its effect always changed. Each of the
1,161 interior successes traded one move for another. All 403 preserved
effects came from exchanging identical moves whose order relative to the
target transformation made no difference. A half turn commutes with both
primitive operations, making it possible to preserve that effect when
either move is exchanged for itself.

| Target | Original calls | Winning effect, seed 0 / 1 | Correlation of intended effect and length, seed 0 / 1 |
|---|---:|---|---:|
| Clockwise quarter turn | 2 | Counterclockwise / Counterclockwise | −0.049 / −0.021 |
| Clockwise quarter turn | 3 | Reflection / Reflection | 0.066 / 0.057 |
| Reflection | 2 | Counterclockwise / Counterclockwise | 0.099 / 0.014 |
| Reflection | 3 | Counterclockwise / Counterclockwise | 0.045 / 0.028 |
| Half turn | 2 | Identity / Half turn | 0.133 / 0.204 |
| Half turn | 3 | Counterclockwise / BAA | 0.060 / 0.111 |

For the two-call half turn on seed 1, shifted groups at the original
indices still performed the half turn on 82/248 successes versus 78/1,032
misses. Across all windows, the correct two-call class scored 0.2042,
just above the one-call identity at 0.1964. On seed 0 the same contest
reversed, with 0.1329 for the half turn versus 0.1885 for identity.
Each target was available as a single token on both seeds. Four final
winners used only one token and all four missed.

## Costs, limits and next test

| Per cue, seed 0 / seed 1 | Aligned | Recut | Shifted | Flat |
|---|---:|---:|---:|---:|
| Observed token types | 4 / 4 | 11 / 11 | 19 / 19 | 2 / 2 |
| Windows | 26,880 / 26,880 | 26,880 / 26,880 | 26,880 / 26,880 | 155,205 / 153,378 |
| Cached spellings | 2,385 / 2,388 | 6,505 / 6,531 | 5,421 / 5,419 | 6,747 / 6,747 |
| Score records | 44 / 44 | 48 / 48 | 48 / 48 | 70 / 70 |

Left / right shifts numbered 630 / 650 on seed 0 and 652 / 628 on seed 1.
Combined first and last piece counts for lengths one through four were
637, 643, 629, 651 on seed 0 and 647, 633, 643, 637 on seed 1. The four
middle lengths stayed fixed. This preserves the grouped window budget
while changing vocabulary, cache size and the association between words
and success. A systematic displacement is one particular failure mode.
This result establishes neither a minimum overlap nor the effect of
every possible segmentation.

**Next proposal.** Give the learner only the raw moves, six slots and
allowed piece lengths of two or three. Infer the cuts from recurring
pieces before each outcome, comparing learned scores with uniform scores
using the same search. Withhold the four original spellings, since they
form a prefix-free dictionary that would give the boundaries away.
Check recovered cuts, early learning and transfer separately.

## Verification

Run `make test verify` on the archive or `make run verify OUT=/tmp/c41-fresh`
with a fresh output path and the original C40 archive. CPU Python 3.12.3
and NumPy 2.4.2. Eleven tests passed, including all 64 original length
patterns in both directions. The [independent audit](../dev/verify_shifted_cuts.py)
checked the original records, primitive paths, offsets, all success bits,
192 checkpoint selections with exact ranks, correlations, frozen maps
and interventions. A fresh run reproduced every file byte for byte.
Chromium checked the viewer at 144 settings at each of three widths.
The closed exam remained sealed.
