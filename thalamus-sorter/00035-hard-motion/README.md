# ts-00035 · When should a motion cue pick one disc?

**Complete · 2026-12-27** · Source `exp/ts-00035` · [Plan](../tasks/00009-hard-motion.md) · [Model](../dev/hard_motion.py) · [Audit](../dev/check_hard_motion.py) · [Reproduce](Makefile)

**Picking one disc fixed the narrow-angle misses.** At 15° and 30°,
blending two positions missed every clean request. Selecting the higher
score hit every one. With a 2° change to the cue, the worst result was
766 of 768 scenes with both requests correct.

**Declining close calls protected the match to the observed cue. It could
still lose the original request.** At 15° separation, turn each cue 7°
toward the opposite motion. The nearest direction changes. Every one of
the 748 accepted forecasts followed that new direction and missed the
original target.

[Change the cue in the viewer](/home/user/data/research/thalamus-sorter/exp_00035/001_hard_motion/comparison.html)
· [All conditions and gates](/home/user/data/research/thalamus-sorter/exp_00035/001_hard_motion/summary.json)
· [Pixels, decisions and forecasts](/home/user/data/research/thalamus-sorter/exp_00035/001_hard_motion/evidence.npz)
· [Checksums](/home/user/data/research/thalamus-sorter/exp_00035/001_hard_motion/SHA256SUMS)

## Try the first request

Leave the viewer on 15°, scene 1, first request. The discs move at 11.25°
and 26.25°. The original example moves at 23.75°. The right disc gets
57.5% of the weight. Its next center is (33.05, 7.51). The blend predicts
(25.28, 8.83) and picking the right disc predicts (33.24, 7.62).

Now choose **+7°**. The earlier cue frame moves while the later one and
both discs stay fixed. The cue direction becomes 16.75°. The hard rule
picks the left disc and the refusal rule declines because its estimated
angular margin is 3.73°. Choose **+14°** and the margin grows to 16.01°.
Now both rules pick the left disc. The original request still points right.

## What changed

The [previous test](../00034-cue-motion/README.md) already established the
ranking on the clean examples. Its shared 2 × 81 matrix learned to predict
motion from local pixel products. We reused its exact frozen weights and
scenes. Replaying the original examples, including the separate midpoint,
gave identical inferred motions, soft gains and forecast positions. Both
direct controls also matched exactly. No weights changed.

Three rules used the same two observed frames of each example and each disc.

- **Blend** used the original softmax of cosine similarities times 12.
- **Pick one** assigned all the input weight to the higher cosine score.
- **Pick or decline** used that same choice only if the two estimated
  angular distances to the example differed by more than 4°.

Only the two weights control which positions and motion features reach
the shared predictor. The matching rules have no access to the original
request, the size of the turn or the true physical angles. There were no
ties or undefined directions. Fixed spatial windows isolate the two discs.

Each gap uses 384 placements, each shown twice with the windows exchanged.
Every scene has two independent requests in randomized order, one for each
disc. Every signed turn reuses those clips. The 768 scenes and 1,536
requests per cell share observations. A hit is within one pixel of the
physical next center. Both requests must hit for a paired success.

## Picking one versus blending

Each cell gives **paired successes out of 768** for the original request.
Positive turns move toward and sometimes past the midpoint. Negative turns
move away. Only the earlier example frame changes. Its speed, contrast
and final center stay fixed.

| Gap | Rule | −14° | −7° | −2° | Clean | +2° | +7° | +14° |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 15° | Blend | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 15° | Pick one | 768 | 768 | 768 | 768 | 766 | 0 | 0 |
| 30° | Blend | 4 | 0 | 0 | 0 | 0 | 0 | 0 |
| 30° | Pick one | 768 | 768 | 768 | 768 | 768 | 766 | 0 |
| 60° | Blend | 768 | 768 | 768 | 765 | 687 | 21 | 0 |
| 60° | Pick one | 768 | 768 | 768 | 768 | 768 | 768 | 768 |
| 120° | Blend | 768 | 768 | 768 | 768 | 768 | 768 | 768 |
| 120° | Pick one | 768 | 768 | 768 | 768 | 768 | 768 | 768 |

At 60° with a +14° turn the two rules differ by all 768 pairs even though
the closest physical direction is unchanged. Reversing the hard gains just
before prediction sent every clean forecast to the other window. Supplying
the intended window directly hit all 1,536 requests per cell at every turn.

The clean hard result was expected from ts-00034 and passed the gate to
release the larger turns. It exceeded 95% separately at both narrow gaps.
All clean and ±2° hard scores passed the required 95% separately at each
gap. The larger turns had no accuracy gate.

## What refusal buys

The original example lies one sixth of the gap toward the other disc. The
closest motion changes after an inward turn larger than one third of the
gap. That boundary is 5°, 10°, 20° or 40°, respectively. The table covers
all five settings where refusal or a change of nearest direction mattered.
In all other settings the refusal rule answered every request and hit both labels every time.

Counts are individual requests out of 1,536. **Original** scores against
the original request. **Nearest** uses the closest physical direction to
the displayed example. Declined requests count as misses in both columns.

| Gap | Turn | Hard original | Hard nearest | Accepted | Accepted original hits | Accepted nearest hits | Accepted wrong original |
|---|---|---:|---:|---:|---:|---:|---:|
| 15° | +2° | 1,534 | 1,534 | 1,326 | 1,326 | 1,326 | 0 |
| 15° | +7° | 34 | 1,502 | 748 | 0 | 748 | 748 |
| 15° | +14° | 0 | 1,536 | 1,536 | 0 | 1,536 | 1,536 |
| 30° | +7° | 1,534 | 1,534 | 1,332 | 1,332 | 1,332 | 0 |
| 30° | +14° | 0 | 1,536 | 1,522 | 0 | 1,522 | 1,522 |

Over the 43,008 scored requests, **all 41,792 accepted forecasts hit
the nearest motion**. The gate declined 1,216 requests to avoid 38 misses
against that label. It also declined 1,178 that would have hit. At 15°
and +2°, this reduced original paired success from 766 to 560 out of 768.
A forced guess can be preferable if skipping a correct answer costs as
much as being wrong.

Of the accepted forecasts, **3,806 missed the original request**. A clear
match to the changed example alone gives no assurance that the intended
target is unchanged. The original and nearest paired counts and conditional
accuracy for every rule are in the linked scores.

## Separate midpoint test

The exact midpoint example has no right side. It has its own trajectory.
There are 384 examples per gap, each shown in both arrangements. The two
left-choice columns count the forced choices before and after exchange.

| Gap | Left as drawn | Left exchanged | Refusals out of 768 | Refusal rate |
|---|---:|---:|---:|---:|
| 15° | 171 | 213 | 732 | 95.3% |
| 30° | 184 | 200 | 748 | 97.4% |
| 60° | 197 | 187 | 742 | 96.6% |
| 120° | 208 | 176 | 706 | 91.9% |

Every forced choice followed the same physical disc when the layout flipped.
Every refusal decision stayed unchanged. Counting both layouts gives 50%
left choices by construction here. All four gaps passed the 80% midpoint
refusal gate and the 90% clean coverage gate. Clean coverage was 100%.

## Limits and reproduction

This is a sensitivity test on one reused seed, controlled angular changes
and constant motion. The chosen 4° threshold is a heuristic. These counts
cannot establish calibration in a natural stream. Preserving a request
after an altered cue may benefit from another observation or a memory of
the earlier request. Neither was supplied here.

Use the topic's Python environment from this directory. The original used
Python 3.12.3, NumPy 2.2.6 and one CPU thread. Set `BASE` to the ts-00034
evidence file if outside the default data location. Its checksum is pinned
in the plan. Reproducing ts-00034 also recreates the source file.

```sh
make test
make verify
make run OUT=/tmp/ts35-copy
make verify OUT=/tmp/ts35-copy
```

All five [focused tests](../dev/test_hard_motion.py) passed. The default
verification reproduced each artifact byte for byte and checked an
independent calculation. The [audit](../dev/check_hard_motion.py) rotates
the saved velocity vectors and redraws every cue, computes angular distances
using vector bearings, combines forecasts after predicting each window and
recounts the scores. It also checks the pixels, masks and coordinates in
the [viewer](../dev/hard_motion.html.in).
