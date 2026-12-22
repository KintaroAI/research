# Task 00316 · Match the prediction check to the training window

The upper limit in [task 00315](00315-envelope.md) was estimated from 24-frame histories, then applied to predictions from only 16 frames. Even A can surprise a model that usually handles A well. Keep that maximum unchanged. Does it identify the new rule more reliably if it is applied to exactly the kind of window that supplied the estimate?

## Test one timing change

At the first possible weight update, 32 observations are available. These images are allowed to decide who learns from this completed example. They cannot choose who originally predicted it. Use the frozen vm-00241 model with its frozen vision, and the same first 24 images for the visual key in every condition.

- **Early** uses the same familiarity mark as Maximum in task 00315, predicting images 17–24 from 1–16.
- **Short** predicts 25–32 from 9–24. It keeps the same 16-frame context length but shifts the target.
- **Full**, primary, predicts 25–32 from 1–24. The comparison with Short isolates history length at identical targets.

Use the same alignment offsets and episodes as task 00315. For random offsets 0–6 the entire 32-frame example starts that many frames into the episode. Follow task 00314 for the single binary mark, slots, compatibility, choice of writer and previous-writer preference. Score all six block orders on both old phases and on the newer seed 315 histories. These data have already informed the question. There are no actual weight updates.

## Keep prediction causal

Every open test uses only the **24 visible frames**. No errors or marks at read time. Pick the highest cosine among occupied slot sums with no preference, preserving the separate evaluation of world identification. Use this same readout for Early, Short and Full. This changes readout relative to task 00315, so verify Early against its writer choices only.

For each condition require 99% of training episodes correct under one fixed assignment, no more than two wrong in a row and at least 95% open identification per world at the end. Advance Full only if it passes all 18, has at most two wrong episodes in each seed 315 order and passes more conditions than Short. Report first uses, per-visit counts, marks by rule and phase, worst streaks and all failed conditions. Independently reconstruct every probe and timing, verify all counts and keep the closed exam sealed. A pass needs fresh sequences before a general claim.
