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

## vm-00483 · Does slowing the visual updates help?

[Report](../00483-slow-vision/README.md) · [Plan](../tasks/00498-slow-vision.md) · [Commands](../00483-slow-vision/Makefile)

Use `slow_vision.py` for the archived vm437 schedule and vm482 probes.
At one tenth of the rate the Discs losses met the 500-update stop rule. At one
hundredth the visual pair still located all 2,048 food centers when given the true
future at 500 updates, while the predictor lost 11.33 percentage points. The drop
was greater than ten points even after leaving out any one of the four recordings.
At 3,000 updates the same run predicted 11.38% of centers and recovered complete
layouts in 194 of 1,224 cursor clips. Those clips span 612 static layouts with and
without a command. This comparison matched update count. It cannot give an estimate
at equal cursor quality or tell us how a live predictor would compensate.

For the two rates, `slow_vision_score.py` evaluates joint preservation and acquisition.
Use `slow_vision_verify.py` to check the schedule, optimizer, pixels, scores and decisions.
Compare old forecast performance separately from reconstruction of the known future
and from reconstruction on the new domain.
