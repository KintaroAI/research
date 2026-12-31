# F580 · Calibrate one-passage trust while keeping every retrieval decision

[F576](../00576-recsa-secondvalue/README.md) learned which half of
the prompts should get a second reading. Visible kept 93.32% of
the prediction gains and Address 93.38%. Test one remaining choice
on requests served by a single passage. Can we improve the initial
mixture weight assigned to that passage without any new LM work?

## Fit on F478 training outcomes alone

Use F576's archived **First** path from the F478 RareKeys panel.
Fit one common calibration per rule over all 6,144 bank trials,
without conditioning on the learned gate or targeting particular
subgroups. Do not use Both, F542 outcomes or skipped-case performance
to choose parameters. No new retrieval, reader training, validation
sweep, gate fit or closed exam.

Let p be the original initial passage mass from F546's duplicate
correction. The recent prompt gets 1 − p. The calibrated mass is

`0.75 × sigmoid(a × logit(p / 0.75) + b)`.

Clip the logit's input to [10⁻¹², 1 − 10⁻¹²] only for calculation.
Evaluate the unmodified input directly at (1, 0). Minimize mean
bits per target over the original 32-target paths. This equals
the negative log of the mixture of whole-continuation likelihoods
divided by 32 because every subsequent update uses the previous
true outcome. Compute in FP64 on CPU. Choose the lowest cost,
breaking ties by the smallest slope then intercept.

* **Calibrated**, primary, chooses slope 0 to 2.5 in steps of
  .05 and intercept −5 to 5 in steps of .1.
* **Offset** searches the same intercepts with slope one.
* **Constant** uses slope zero. **Original** uses (1, 0).

## Fixed transfer

Freeze all four mappings before applying them to F542 Mix.
For Visible, Address and the F576 sampled Random policy use
the original masks of exactly 32 second calls per 64 requests.
For every request with two passages use the **original unchanged
Both forecast**. For every other request recalibrate only the
original First prior. Freeze the single-passage feature the old
gate saw. Also apply the same calibration to **always one**
and keep always both unchanged. Score all 32 predictions
sequentially. Reuse F576's measured padded rows and report the
additional scalar operations. No claim about wall-clock time.

## Decisions

Primary is Calibrated with Visible. Check Calibrated with Address
separately. Compare the frozen deployment with the original at
the same quota. Require a positive change with positive lower
bound to claim improved calibration. Also apply F576's target
to each deployment. Retain at least 95% of Both's balanced savings
over Recent with a positive lower bound on the margin above 90%.
Beat expected random assignment with a positive lower bound at
the same calibration. Reduce hidden and output rows by at least
15%. Extra missing cost versus Both must be at most .001 bits
per target with upper bound below .002 and at most two points
more harmed missing continuations. Require both improved
calibration and target for primary success. A point miss is
negative, a bound miss alone inconclusive. Other mappings,
realized random controls and always one are descriptive.

Use 5,000 paired bootstrap draws of whole streams (12 per shard,
128 stories per stream) with F576 seed 5491 and fixed fits,
decisions and groups. Report the fraction harmed, first-target
effect, average initial weight and balanced improvement separately.
Preserve negative and inconclusive effects.

## Checks

Verify the entire F576 input chain and disjointness. Reconstruct
both original prices and the fixed decisions before fitting.
Verify likelihood equivalence, exact quota and cost accounting,
a known calibration case with a nontrivial optimum, exchanged
inputs and changed later outcomes. Verify independently on CPU
using direct prefix likelihoods, refit all mappings, reconstruct
the schedules, compare each issued forecast, bootstrap and decisions.
