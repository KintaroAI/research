# Task 00313 · Account for the range of each visual pattern

On the 32 fresh films prepared for [task 00312](00312-transitions.md), Guard assigned 777 pure A windows to D. D had no pure errors. The sums built by Guard in task 00306 contain enough information to estimate the natural variation of each group. The mean distance to the unit center is about 0.015 for D and 0.227 for A. A window that looks equally close to the two may be unusually far from D.

## One mechanism

Keep the final sums, counts and slot mapping of [task 00311](00311-handoffs.md). For a unit key and center, take the distance to be one minus the cosine. For slot i let r_i be one minus the norm of the sum divided by its count. This equals its mean training distance to its final center. Let m be the simple mean of the three r values.

- Guard minimizes distance, keeping the previous choice within 0.05 of the best.
- **Radius**, primary, minimizes m times (distance divided by r_i plus the natural logarithm of r_i), with the same 0.05 allowance. This is the form of a spherical Gaussian cost per coordinate up to common terms and scaling. Use it only as a decision score. The keys are unit vectors with correlated coordinates, so this is a heuristic. For equal radii the ordering and the allowance reduce to Guard.
- Ratio omits the logarithm to check whether dividing by the radius alone suffices.
- Nearest omits the preference and uses the raw distance.

No weight, key or radius updates. All decisions use exactly 24 observed frames. Use the previous decision only within a film. No world labels at deployment.

## Prospective test

Report the earlier 32 development films separately. Draw 64 further rapid 3,000-frame films (seed family 313) on disjoint board orbits with the task 00312 generator. Keep the first 32 unchanged. In the remaining 32 insert 500 frames of Discs just before the first changed-rule image at or after frame index 1200. Use successive disjoint blocks of the passive seed 313 stream, a competitor absent from the earlier films. Do not clear any state on entry or return. These are abrupt cuts. The rule reversals within the letter stream retain the board. No screening or modification of the development or prospective draws based on candidate performance.

Use the same 32-frame purity and eight-correct recovery measures as task 00311. Count wrong decisions on pure windows by source and destination, the longest uninterrupted such run, mixed decisions, changes and per-film failures. Count unresolved changes even at a truncated end. Check each decision, radius, input and metric independently. Preserve the closed exam.

## Decision

Require Radius to cut the number of mistaken pure decisions at least in half on the pooled fresh films compared with Guard, and to reach at least 99% pure accuracy for each represented rule in each fresh group. Require no error streak over eight and at least 95% recoveries within 31 frames per fresh group. Check the cost to motion, the delays, cases of extra switching and the two controls. An exact tie at zero errors cannot demonstrate improvement. If Radius fails, report which condition is limiting even if the total improves. Any deployment still needs a training comparison.
