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

## vm-00484 · Select between two existing visual pairs

[Report](../00484-visual-choice/README.md) · [Plan](../tasks/00499-visual-choice.md) · [Commands](../00484-visual-choice/Makefile)

`visual_choice.py` receives a permuted stack of four-frame observations only.
Run the intact Original and Standard (Clean 3k) visual pairs, compare sums of
absolute reconstruction errors in byte values, and keep Original on ties.
The choice stays fixed across the downstream history and decoder. In
`visual_choice_score.py`, score only after the decision log is locked. The
universal predictor stays frozen. The downstream task itself is still supplied.

This matched the source-based choice on all 3,144 inputs. Original kept its
88.09% letter and 55.91% food forecasting, Standard recovered all 1,224 static
cursor clips. Peak brightness also separates the sources. There are only 512
distinct four-frame inputs among the 896 letter histories. These results do not
establish that the same rule can learn skills, identify the task or distinguish
worlds with similar visual statistics.

Use the native batch shapes for exact archive checks. Batch size changes
quantization. `visual_choice_verify.py` confirms decisions and chosen outputs.
The additional CPU comparison on both alternatives found 30 pixels differing
by two gray levels on rejected Standard outputs. No selected output or displayed
example exceeded the original one-level tolerance.

## vm-00485 · Does the visual selector tolerate a new intensity range?

[Report](../00485-visual-range/README.md) · [Plan](../tasks/00500-visual-range.md) · [Commands](../00485-visual-range/Makefile)

**Failed the preset CPU and GPU pixel agreement checks.** The diagnostic scores
do not qualify as a passing run. `visual_range.py` maps the minimum and maximum
of each observed clip to 0 and 255 solely for the choice of visual pair. Raw
images still feed the downstream task. `visual_range_audit.py` checks transformed
bytes, pixel differences, error sums, decisions and the unchanged raw controls.
`visual_range_verify.py` recounts the diagnostic measurements.

On the transformed clips the maximum pixel differences were 28 and 32, above
the limit of three. Both devices made the same 3,144 choices. Only one used
Standard, on a Discs clip. The resulting rule recovered no cursor layout
exactly. This intervention changed the whole intensity distribution and the
reconstruction quality. It cannot isolate the role of peak brightness in vm484.
Keep the failure visible when citing the result.
