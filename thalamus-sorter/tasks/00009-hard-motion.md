# Task 00009 · When should a motion cue pick one disc?

**Date** 2026-12-27

**Status** Complete. [Results](../00035-hard-motion/README.md)

## Question

In [ts-00034](../00034-cue-motion/README.md) the correct disc got more gain
on every clean request. At separations of 15° and 30° the two next positions
were far enough apart that averaging missed both discs. Does picking the
higher gain recover the narrow cases? When the example becomes ambiguous,
can the same pixel estimates tell the receiver when to refuse?

The clean hard result is predictable from the archived rankings and direct
forecasts. Treat it as an implementation check. The new evidence is the
response to controlled changes in cue direction and the refusal tradeoff.

## Freeze and replay

CPU only. Reuse the seed 34001 archive `exp_00034/001_cue_motion/evidence.npz`
with SHA-256 `be6e44e3e3c5496955d16cf8266b6cb74f952f056f015fa6452e897b562377f4`.
No fitting or tuning. Retain the shared 2 × 81 motion map, the exact scene
pixels, original examples, query orders and exchanged arrangements. At
each of 15°, 30°, 60° and 120° there are 384 placements, each with two
window arrangements and two intended targets per arrangement. The resulting
768 scenes and 1,536 requests per gap share observations.

Use only the two observed frames of the example and of each local patch
for inference. Retain ts-00034's normalized local lag products, centroids,
cosine scores, softmax multiplier 12 and downstream pooled predictor.
Require exact replay of the unperturbed inferred motions, soft gains and
next centers, including the original independent midpoint cue. Require
exact replay of both labeled direct predictions and unchanged weights.
Stop on any mismatch.

## Rules

- **Soft.** Preserve the original gains.
- **Hard.** Give gain one to the side with higher inferred cosine and zero
  to the other. Force a tie left and report tie counts.
- **Refuse.** Use the same hard prediction only if the two estimated
  angular distances to the example differ by more than 4°. Distances are
  shortest angles in degrees between inferred motion vectors. Refuse at
  equality or on an undefined direction. There is no forecast on refusal.
- Reverse the gains just before pooling to check which disc the hard
  predictor follows. Supply the originally intended window as a direct
  labeled ceiling for the intended task. Neither control changes fitting
  or scoring for the three primary rules.

## Perturb the preceding example only

Keep each cue's final center, speed, contrast and last frame fixed. Redraw
the earlier frame using the same renderer with its motion rotated by 2°,
7° or 14° in **both** directions. Positive means toward and possibly past
the original midpoint, negative means away. Apply each signed condition
to both queries on every arrangement. There is no fresh randomness.
Preserve the clean query and use the same altered pixels for all rules.
Test the original exact midpoint separately, with no correct side.

The original request lies one sixth of the gap away from its intended
disc. Therefore an inward change beyond 5°, 10°, 20° or 40° respectively
crosses the midpoint. Score two objectives separately. The **intended**
disc stays fixed. The **visible nearest** disc is the one whose physical
direction is closest to the altered example's physical direction. These
labels enter evaluation only. No tested signed change produces an exact
tie. Following the visible cue across this boundary can lose the original
intent even with perfect estimation.

## Checks and decisions

1. Run the clean, midpoint and ±2° checks first. **Skip ±7° and ±14°
   unless clean hard paired success exceeds 95% separately at both
   15° and 30°.** Report any stop. Do not tune or rerun.
2. At each separation require at least 95% hard paired success on the
   clean, +2° and −2° tests separately. A paired hit requires both
   forecasts in that scene within one pixel, inclusive, of their own
   intended physical next centers.
3. At each separation require at least 90% clean request coverage with
   refusal enabled and at least 80% refusal on exact midpoint queries.
   Report the forecast and refusal decisions separately even if one fails.
4. For ±7° and ±14° report all outcomes without an accuracy gate. Show
   which errors reflect changes in the nearest target.

Report individual and paired hits under both labels, coverage, accuracy
among accepted requests and accepted wrong-intent choices. Refusals count
as misses in overall accuracy. A zero-coverage conditional rate is undefined.
At exact midpoint report refusal, forced side bias and behavior under the
window exchange, without any accuracy label. Include direct and reversed
controls. Save raw evidence, scores, checksums and an offline viewer. Use
focused tests and a separate pixel-based recount to verify the decisions,
scores and viewer. Keep the fixed windows and one reused seed explicit.
