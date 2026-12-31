# F470 · Tell a weak match from a strong one

[F465](../00465-recsa-permit/README.md) has one measure of retrieval
quality, a sigmoid of the difference between the best remote and recent
similarities. It gives the same weight when both are weak as when both
are strong. Test providing absolute match strengths to the permission
gate. Keep the paired tests, training sample, reader, forecasts, targets
and relative blends at both endpoints.

## Separate signal from objective

Use F465's predictions for 4,096 training triplets. Add the two
best cosine scores with −2 for an empty set. Standardize on training
examples only. Initialize from the same untrained network with zero
weights on new features. Repeat F465 at the 10% interruption prior
as a check. Fit three variants at that prior, rate, steps and optimizer.

* **Strength** is primary. Keep the original log loss and both new features.
* **Class** changes only the objective from F465. Minimize binary
  cross entropy to detect the synthetic interruption. Keep the
  original 16 features.
* **Both** uses absolute scores and binary cross entropy together.

Take the sigmoid prediction as permission to move from the
.04 bit cap to Typed. Compare to shifted permissions. The label
comes from placement in training only. There is no name identity,
correct alternative, edit type, location, panel length or upcoming token
at inference. Score every ordinary position.

## Decisions

Apply F465 criteria to each arm independently. Keep 90% of the
relevant Recent or Copy counts at all four placements. Improve at
least 20 full-vocabulary top choices and save at least .25 bits
versus Recent at 4K interruptions, with positive 95% lower bounds.
Require upper bounds of .002 bits of ordinary cost, .05 on eligible
ordinary words and .05 on intact 4K names. The personalization
test needs .005 bits saved on eligible words versus shifting the gate
and a positive lower bound. Reuse F465 grouping and draws. Negative
for point misses and inconclusive for interval-only misses. These
are open development checks with artificial interruptions.

Stop for changed inputs, failed F465 restoration or nonfinite values.
Check source scores, including empty sets and ties. Require matched
initial outputs, weighted objective controls, fresh replay and
independent CPU reproduction of permissions, distributions, ranks,
costs, bootstrap bounds and outcomes.
