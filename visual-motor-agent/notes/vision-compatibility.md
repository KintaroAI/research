# Keeping the visual representation compatible with learned forecasts

## vm-00482 · Can the visual pathway alone make a learned skill inaccessible?

[Report](../00482-vision-drift/README.md) · [Plan](../tasks/00497-vision-drift.md) · [Commands](../00482-vision-drift/Makefile)

`vision_drift.py` applies the same frozen vm241 predictor at 960k to the original vm222
encoder and decoder and three pairs taken after vm437 Clean continued from them. It also
crosses each newer half with its original counterpart. The inputs are the four open
recordings. Never use the true-future reconstruction as a forecast input. It is a control
for the combined visual pathway. An output that still looks recognizable can correspond to
an internal code the predictor can no longer use.

With both halves from Clean after 500 steps the food forecast dropped from 55.91% to
1.61%. The same decoder and encoder located 96.97% of food discs when supplied the
true future. This already lost 3.03 percentage points in reconstruction, above the
two-point preservation limit. At 20k both reconstruction and prediction had deteriorated.
This test changed the training domain, objective and optimizer together. The predictor
never learned during this test, so the result measures the cost of replacing vision.
The [paired live-training question](../ARCHITECTURE.md#deferred-test-of-forgetting-with-frozen-and-live-vision-2026-12-20)
remains open.

Use `make test`, then `make run CARD=0 OUT=/tmp/vision482` in a new folder.
`vision_drift_score.py` scores each endpoint on the exact same target set.
`vision_drift_verify.py` recounts the outcomes by direct template comparison and checks
selected forecasts on CPU. Inspect combined accuracy, misses and painted area together.
