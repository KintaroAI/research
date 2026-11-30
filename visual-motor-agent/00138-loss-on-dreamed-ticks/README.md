# vm-00138: A Loss on Dreamed Ticks

**Date:** 2026-11-29
**Status:** Running (seed 1, two runs an arm: a look)
**Source:** `dev/` (not yet tagged)
**Outputs:** `~/data/research/visual-motor-agent/exp_00138/`
**Task plan:** [`../tasks/00151-loss-on-dreamed-ticks.md`](../tasks/00151-loss-on-dreamed-ticks.md)

## Goal

Step 3 of the three steps the owner took on 2026-11-29 ("yes please, that sounds good for #1 and #2 and queue #3 after it"). vm-00137 found that a dreamed disc is not lost but misplaced, that the frame code keeps a disc's place to .03 px and the predictor does not use it, and that the error is there at the first dreamed tick and grows in the dream.

Here the code model's predictor also learns from dreamed ticks 2 to 8 (`dev/latent_wm.py --ahead 8`): the dreamed code against the eye's code of the real frame, and the frame painted from it against the real frame, with the gradient passed back through the dream. A control (mine) feeds the dreamed codes in again without their gradient. Two runs an arm, the disc world, 60,000 ticks.

The report follows when the lives are scored.
