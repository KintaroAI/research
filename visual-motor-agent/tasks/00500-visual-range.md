# Task 00500 · Can four frames choose vision after every clip spans the same intensity range?

[vm484](../00484-visual-choice/README.md) chose the source-labeled pair on all
3,144 examples. Maximum brightness alone separated those sources. Remove the
original intensity endpoints from the decision and ask whether the same
frozen pairs still support old forecasts and sharp cursor reconstruction.

## One change

Use the [vm484 protocol](00499-visual-choice.md) and exactly the same 896 A,
1,024 Discs and 1,224 cursor examples. Give the decision function only the
shuffled last four observed grayscale frames per example. Retain the
NumPy default_rng(48401) permutation and full batches of 64 with a final
batch of eight. The open recordings remain 1001, 3001, 3002 and 3003.

Within each four-frame clip, let lo and hi be its smallest and largest
observed bytes and d = hi − lo. For every pixel x use the same integer rule
`((x - lo) * 255 + d // 2) // d` with signed 32-bit arithmetic. This rounds
half up. Map a constant clip to 127 everywhere and count it. Check that all
other clips span 0 through 255. Use one range across space and time.
No statistics from other clips, labels, earlier history or future targets.

Reconstruct this transformed input with the intact frozen Original
([vm222](../00222-duration/README.md) at 80k) and Standard
([vm437 Clean](../00437-board-vision/README.md) at 3k) pairs. Sum absolute
differences from the **transformed** input over the 16,384 grayscale bytes.
Choose Standard only when strictly better. Save the permutation, both sums,
choices, ties and transformed pixels before reading downstream answers.
Keep the original raw images for every subsequent operation. In particular,
reconstruct cursor boards from the original raw input. Only the decision sees
the new range. Do not train, tune, open the closed exam or add a second change.

## Controls and decision

Use the same [vm241](../00241-discs/README.md) 960k predictor for all
24-frame histories with the chosen pair held through decoding. Reuse
[vm483](../00483-slow-vision/README.md) raw forecast, true-future reconstruction
and still outputs, and vm484 raw cursor reconstructions from its mixed batches.
Use the same fixed vm483 error references for computing cursor gains.

Compare the new rule with always Original, always Standard, the original
vm484 choices, and the labeled reference (Original on A and Discs, Standard
on cursor). Add the vm484 shuffle procedure applied to the **new** choices,
one position forward around the fixed random order before restoring canonical
order. This control keeps the number of uses per pair exactly fixed.

A pass requires both forecasts to lose strictly less than ten percentage
points against Original, at least 1,163 exact cursor clips, and at least 75%
of Standard's gain over Original on **each** of board-edge and occupied-tile
mean absolute error. Count 14,336 A glyphs at +7 and 2,048 solid Discs
centers within two pixels at +8. Use unrounded counts and errors. If the
shuffled choices also pass, evidence for selective routing is inconclusive.
Report the separate vm437 sharpness check of at least 99% exact clips, edge
error at most 10 and at least 99% correct lit commands for every control.

## Precision and checks fixed in advance

1. Verify the parent file and checkpoint hashes. Regenerate the open observed
   clips and their order. Require byte-for-byte equality with vm484 raw inputs,
   both mixed raw repaints, error sums and all 3,144 original decisions when
   run in the original GPU batch shapes. Recompute the affine transform
   independently using exact integer arithmetic. Require every transformed
   byte to agree. Require exact choice and error reproduction from the saved
   transformed inputs and GPU outputs, including all ties.
2. Compare a second independent CPU forward pass on **all** transformed
   inputs with both GPU candidates. Require 3,144 identical choices and
   agreement on ties. For each candidate require the mean absolute error
   score on every clip within 0.05 gray levels per pixel, at least 99.99%
   of all reconstructed bytes within one level, and no byte differing by
   more than three. Report full difference histograms, maxima and counts
   above one separately for each pair, selected, rejected and displayed
   cases. These thresholds are specific to the transformed evidence.
   vm484 saw occasional differences of two on unused repaints. Choices
   and raw reference controls still require exact agreement.
3. For the unchanged downstream data require exact array selection and
   exact metric agreement with vm484 for both fixed controls, the old
   selector and the labeled reference. Recount each arm from the actual
   selected pixels. Keep the vm484 one-level CPU tolerance for the raw
   downstream replay on the same 28 fixed cases including every displayed
   case for both pairs. Use the same displayed examples as vm484. If any
   required check fails, halt the positive interpretation, document it
   and investigate before proceeding. No thresholds changed after seeing
   scores.

## Remaining cues and limitations

Report choices, flips versus vm484, margins and ties by source. Include
per-recording forecast counts, matched changes, reconstructions, still
images, alternate food centers, missing and area checks, cursor groups,
command accuracy and false lights. Show the observed transformation, both
repaints and raw task outputs in a viewer and video. Include the extra
reconstruction cost for routing cursor inputs.

After decisions are locked, tabulate per-source ranges of clip mean,
population standard deviation, fraction of pixels at maximum, number of
distinct levels and mean absolute change between consecutive frames.
Count constant clips and distinct clips. Flag any of those scalar ranges
that separate all cursor inputs from both old worlds without overlap.
Do not use those diagnostics to decide routes. Equalizing extrema can
leave histogram, geometry and motion cues. A failure could also reflect
distortion of the inputs the visual modules learned to reconstruct.
