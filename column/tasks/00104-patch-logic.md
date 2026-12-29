# 00104 · Can tiny attention cells pass a visual distinction to another plane?

**28 December 2026** · [C113](../00113-patch-logic/README.md) · [Admission rules](00104-patch-logic.json)

[C109](../00109-recombine-detectors/README.md) reused binary tables with
supplied connections. [V73](../../visual-motor-agent/00073-log-summaries/README.md)
measured the cost of looking at nearby summaries. Can a learned spatial
plane support a nonlinear comparison between patches that never see both
operands? If so, try learning which neighbors to read next. This pilot
supplies geometry and trains with backpropagation.

## Static open images

Each image is 40 × 40 grayscale. Inside each of four 8 × 8 regions starting
at coordinates 8 and 24 on each axis, place a 4 × 4 marker at integer
offsets 0 through 4. A marker has two white rows over two black ones or
the reverse (+1 and −1). Other pixels are uniform noise in [−0.1, 0.1].
Draw one background and four offsets independently per scene, then
render all 16 marker assignments on it. Train on even x+y offsets only.
Hold out odd offsets for every marker. All 16 logical inputs recur, while
the positions and backgrounds change. No actions, sequence or video codec.

Unfold 16 × 16 patches at stride eight. All 16 patches see exactly one
complete marker. Four adjacent patches see the same one. Read each of
the four sides of the square using the eight messages from its two 2 × 2
quadrants. Predict whether the two markers differ. The four answers share
operands and determine one another given the other three. Count exact
images as well as answers. A single patch has access to at most one
operand, which is independent of a side's label within each scene.

## Cells and controls

A shared sender attends to all 256 pixel tokens (intensity, local x, local y)
with two queries. Two residual blocks each update a six-number state with
softmax attention and a width-ten ReLU feedforward layer. Publish a learned
three-number vector per patch. A separate tiny receiver of the same form
reads eight such tokens and emits a logit, sharing weights across sides.
Keep each cell below 1,000 trainable scalars. Count work and parameters.

- **Contrast**, primary. Initialize the sender's first query biases
  to +5 and −5 on intensity and zero on x and y, so each can start by
  attending to one extreme. Both are trainable. No orientation labels.
- **Random** removes that initialization, holding every other weight
  fixed at the same start. This tests dependence on the visual prior.
- **Linear** replaces the sender with one learned affine 256-to-3 projection.
  Give it the identical initial receiver, targets, streams and updates.
  This simple alternative can use more parameters. No speed claim.
- **Broken**, evaluation only. Feed the same trained receiver a different
  second quadrant from the same image. Never supply that operand. This
  preserves the marginal message distribution and must yield exactly half
  correct per edge by construction. Also try the two unused diagonal
  connections intact without updating, as an exploratory transfer check.

## Prerequisites

A damaged encoder could erase the narrow stripes. Use a known setting of
the **actual two cells** from pixels through the plane to the final readout.
The sender contrasts vertical centers of light and dark with intensity
query biases ±8. The receiver takes the absolute mean via two ReLUs and
thresholds at 1/8. Recover every marker from each of its four messages and
every side and diagonal answer for each pair of bit values. Independently
compare patch contents to direct pixel slices and recover labels from the
rendered frames. Evaluate both even and odd offsets on separate setup
scenes (26 even, 24 odd, every offset twice per marker, seed 11300).
Check exact 50% broken on every route and that flipping one marker changes
exactly its incident predictions. Requalify for changes to inputs,
representation, scorer or wiring. Stop if any gate fails. Never fit on
these settings or scenes. Record campaign admission before main work.

## Fixed test and stop

Use the RTX 3090 only. Two starts 11301 and 11302, train scene seeds
21301 and 21302 and held seeds 31301 and 31302 respectively. Fit 768
Adam steps at 0.005 per arm, batch four fresh scenes (64 images), binary
cross-entropy on four side labels only. Score before each update.
Evaluate without adaptation at 0, 64, 256 and 768 on 120 new held scenes
per start (each of the 12 offsets ten times per marker). Fix the final
checkpoint. Save predictions, latent examples, weights, losses and costs.

Call the construction successful only if **Contrast on both starts** at
768 gets at least 99% of 7,680 held side answers, 96% of 1,920 whole
images and 95% in each of 16 side × ordered bit-pair groups (480 each).
Require exactly half with broken wiring per side. These pilot targets
ask for near-exact logic on clean shapes. Four one-percent side error
budgets allow at most four percent defective images. Report all arms,
worst groups and diagonal transfer even on a miss. A split across seeds
is inconclusive. Two misses are negative at this budget. No retuning or
extra seeds. Recompute the final scores from saved weights independently,
checking the input split and wiring. Stop on leakage, scorer disagreement,
failed prerequisite, one completed comparison or sixty minutes including
preparation after lab start. Keep the closed exam sealed.
