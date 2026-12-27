# Task 00008 · Can a motion example steer the next position forecast?

**Date** 2026-12-27

**Status** Planned. [Experiment ts-00034](../00034-cue-motion/README.md)

## Question

A disc moves briefly. Two discs then move across a fresh scene. Predict the
next center of whichever disc moves most like the example. Can changing only
the preceding example redirect the same frozen predictor on the first try?
Does exchanging the incoming gains reverse its forecast?

## Learn one local prediction rule

Use CPU and one random seed, 34001. Give a local receiver two successive
24 × 24 grayscale patches containing a single radius-1.8 antialiased disc
against black. Randomize the last observed center independently within
[6,18] on both axes, the speed within [1.2,2.5] pixels per step and the
intensity within [160,240]. Keep the velocity constant. The first frame
precedes this center by one step. A third frame is available for training
or scoring only. No boundaries, collisions or occlusions.

Compute the 81 sums of previous intensity times current intensity for
integer offsets from −4 through +4 on each axis with zero padding. Normalize
this vector to unit length. Also read the current intensity centroid. Train
one shared 2 × 81 matrix from zeros on 512 single-disc clips. Use 64 shuffled
cycles of eight headings, multiples of 45 degrees. At each step use a local
delta update, learning rate 0.25, to predict the change from the current
centroid to the next one measured from pixels. No engine coordinates,
velocities, angles or match labels enter learning.

Freeze the matrix before making any evaluation examples. Probe 128 fresh
single-disc clips at the same eight headings. **Stop before two-disc testing
if fewer than 95% of the next centers fall within one pixel.** Report that
failure with its examples. No tuning.

## Same scene, different cues

Each scene places two independent trajectories in fixed adjacent windows of
a 24 × 48 image. Use identical contrast for both discs. Their motion directions
are base and base plus separation, modulo 360 degrees. Use 24 bases of
11.25 + 15j degrees for j from 0 through 23. For each of 15, 30, 60 and
120 degrees of separation generate 16 fresh placements per base. Include
both arrangements of every pair, swapping the two windows without reflecting
motion. This gives 768 scenes per separation and 3,072 altogether.

Present the exact same observed scene for each of two distinct preceding
two-frame examples. Their directions are one sixth and five sixths of the
way along the shorter arc between the disc directions. Generate cue centers,
speeds and intensities independently from the scene. Randomize which example
comes first. Keep the example pair with both arrangements. Add an ambiguous
midpoint cue, unscored for accuracy. All test headings are absent from fitting.
Every query starts independently with no adaptation or accumulated state.

Match the cue's inferred motion to each local inferred motion by cosine.
Set two gains with a softmax over these scores multiplied by 12. The cue
can only change those gains. Weight each incoming global centroid and
local offset vector, sum each type over the two windows, and send only
the two sums to the predictor. Its single output is the weighted centroid
plus the learned matrix applied to the weighted offset vector. The predictor
has no separate cue, winner ID, target or access to both candidates.

## Controls and checks

- Equal gains of one half each and a shuffled cue control. Reassign cue
  pairs across distinct placements at the same separation by a fixed
  random derangement, keeping both arrangements together.
- Reverse the two inferred gains just before prediction. Keep the cue,
  scene and original match scores fixed. Score the result against both
  the requested and the other disc.
- Supply the correct window directly with gain one as a labeled diagnostic
  only. Also hold the correct disc's latest centroid still to check that
  one step of motion matters at the chosen tolerance.
- Replace the learned cosine inputs with the two flattened raw pixel
  patches concatenated over time. Also compare cosine on the 81 unprojected
  offset products. Both retain the same gain rule and trained forecaster.

Score against the next physical center within one pixel, including equality.
Record the higher-gain choice (a tie earns no choice hit), next-center error,
individual and paired hits, first-query hits, preference strength, midpoint
imbalance, cue direction error and direct forecast quality by separation.
Paired success requires both requests on a scene to land on their own targets.
Check identical scene bytes, disjoint angles, unchanged weights and opposite
arrangements. Recount from raw evidence with an independent implementation.
Save pixels, decisions, parameters, costs and an offline comparison viewer.

## Decision

Require all of the following at 60 and 120 degrees **separately**.

- At least 97% direct hits, 95% of requests giving the target more weight
  and 85% of scenes with both requested positions correct.
- Paired success at least 30 percentage points above shuffled cues and
  at least 60 points above equal gains.
- With reversed gains at least 85% of individual forecasts land on the
  other disc and at most 10% still land on the requested disc.

Additionally require mean target gain at 15 degrees to be at least ten
percentage points lower than at 120 degrees. Report the two narrow gaps
even if they fail and keep the midpoint separate. Compare the learned
motion match to both fixed alternatives without requiring superiority.
A pass tests a mechanism with deliberately separated regions, a fixed
motion feature, a shared locally trained decoder and an imposed gain rule.
It cannot establish how to discover regions or learn the attention rule.
