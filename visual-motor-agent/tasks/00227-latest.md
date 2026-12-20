# Task 00227 · Can the corrections learn and retain without replay?

Plan before implementation, 2026-12-20. The owner approved the no-replay follow-up to vm-00211 through 480k with a 60k comparison. Two seeds, one new training rule, no changes from interim scores. The final exam stays closed.

## Training

Start each seed from the same frozen vm-00207 Dense 60k checkpoint and freshly initialized vm-00211 gate and bank. Keep the losses, optimizer, routing and eight-frame horizon. Give each optimizer step **one newest 32-frame window**. The first 24 frames are input, the last eight targets. Do not sample a history buffer. Consecutive windows overlap by 31 frames and AdamW still carries its running moments. Require one update on every valid tick and no update crossing a 500-frame reset.

Use the original episodes 0–119 through 60k. Extend with fresh episodes 120–959 from the same generator and seed. Assignment 0 occurs live for the first 20k ticks only. Then alternate assignments 1 and 2 by episode. Finish both 480k lives unconditionally. Check the original prefix, initial corrections and frozen tensors, actual input indices and optimizer count. Compare the original 56,280 steps at 60k and the original 450,240 window presentations at 480k. The latter changes the number of optimizer steps, footage and assignment mix.

## Readings set before training

Use recordings 1001 and 3001–3003, all six assignments, 128 regular starts and the established correct-shade detector. Primary measure is individual accuracy within two pixels at +16, averaging rates equally over recordings and relevant assignments. Report +8, +32 and all-three accuracy as well. Read 10k, 20k, 25k, 30k, 35k–60k every 5k, 120k, 240k, 360k and 455k–480k every 5k. Report the exact endpoints and both six-save means, per seed. Use identical frozen Dense controls and the archived vm-00211 replay scores on matching evaluations.

- First measure acquisition on assignment 0 at 20k compared with Dense. Require a two-point gain for a clear new skill. Then ask whether its score stays within two percentage points of that switch (or improves) at both late means. Compare with Dense throughout. Tracking an already competent frozen model alone cannot establish retention. Count which switch hits remain correct at 60k and 480k, particularly those Dense missed.
- Report assignments 1 and 2 separately and combined, and unseen combinations 3–5. Call no replay competitive if it is at most two points below the vm-00211 late mean on each of first, later and unseen at +16 in both seeds. Check at both budgets separately. Compare the two late means within each run for a two-point benefit from extending training. Use the same margin in both seeds, with no pooling to rescue a failed comparison.
- At 60k and 480k repeat vm-00211's four fixed shuffles on the unseen combinations, preserving pair counts and destination weights. Verify identity replay. Report actual pair changes and whether normal wins by two points in each seed. Sensitivity to mismatched pairs alone does not show useful corrections. Use the same preselected scenes for a side-by-side movie.

All three training assignments were already seen by the frozen Dense predictor. This tests turnover and generalization of corrections, not learning a completely new world from scratch.
