# Task 00319 · Does correcting the routing mistakes help the learner?

[Task 00313](00313-radius.md) routed every single-rule training window correctly with Radius. It also sent more mixed examples to A. Use exactly the same observations, checkpoints and update count as All in [task 00312](00312-transitions.md). Isolate the effects of these two changes on retained skills.

## Change only the writer

Reuse the recorded visual scores for 32 rapid 3,000-frame films. Reconstruct each frame, assignment and input digest. Guard and Radius use only the first 24 frames of each 32-frame example and the previous choice. Use **Guard** from the archived All training run as the reference. Train two additional arms.

- **Patch** uses Radius on single-rule examples and Guard on mixed examples. This privileged control isolates the 777 corrections to A assignments. It needs boundary labels and is only for diagnosis.
- **Radius** uses Radius on every example, with no such information. This is the primary candidate. Its choices are calculated continuously, including through all mixed examples, for both arms.

Keep the full sequence of 95,008 updates in both arms. Keep the packed model, three initial slots, rate, optimizer, clocks, frozen vision and film starts of task 00312. Keep exactly the same readout for scoring so that test-time selection never contributes to the difference. No replay. This is one development stream with known initial skills and mature centers. The earlier data were used in designing Radius.

## Comparison

Use the same open tests at 0, 500, 3k, 6k, 12k, 24k, 48k and 96k ticks, including forced and suffix scores. Compare the mean joint score over the last three checks. Report the change from Guard to Patch and from Patch to Radius separately. Attribute those changes only in this order. The assignments can interact through learning.

Advance Radius on skill retention if it keeps joint at least 60%, D at least 80% and Discs food at least 45% throughout and raises the late mean by at least two points against Guard. A drop of at least two points counts as harm. Smaller differences are unresolved. Also report any transient failure and minimum D. Stop on failed integrity or nonfinite scores. Keep all readings otherwise.

Check correspondence to both earlier archives, the exact set of changes, all starting and unchanged state, and clocks. Check identical traces through the first differing update in each comparison. Independently replay the first 500 ticks of both new arms, then recount the open predictions. Keep the closed exam sealed.
