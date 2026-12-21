# Task 00231 · Continue the competing Transformers to 480k

Plan before either new life, 2026-12-20. The owner requested longer training of vm-00214. Use the previous long horizon of 480k total ticks. Include the fixed random router of task 00230 at the same horizon to keep the comparison matched.

## Training

Continue Twenty and Solo from the exact vm-00214 60k weights and optimizer states. Continue Random from vm-00215 at 60k. Keep both seeds, the same device per seed and complete gate state including the selection history. Validate that saving and restoring preserves the next updates, private clocks and optimizer moments. Do not reset the learning schedule. The frozen codec and no-replay protocol stay as in vm-00214. Use vm-00212's exact extended tape through 960 episodes, one new 32-frame window each eligible tick, 393,960 additional updates per arm and seed. Assignment 0 stays absent. Assignments 1 and 2 alternate every 500 ticks. Save at 120k, 240k, 360k, then 455k through 480k every 5k. No tuning, extra arms or final exam.

## Readings

Re-use the verified tick-20k and 35k–60k controls, and repeat the full open-recording protocol at all new saves. Report +8, +16, +32 individual and +16 joint accuracy for all three groups. Primary is mean unseen +16 over 455k–480k minus the matched early mean over 35k–60k. Ask for at least two percentage points of improvement in both seeds. Separately require two points for a lead over Solo, over Random and over frozen Dense, using paired seeds and leaving out each matched save. Report the same change for each arm, with the earlier local correction reference for context.

Read retention from the original 20k first-assignment measurement and the two later periods, requiring two points acquired over Dense and at most two lost in either period for both seeds. Check hits surviving to each endpoint. At 480k repeat the same four schedule reassignments, with a two-point lead over reassignment in both seeds as evidence the choices help. Report effective participation, peak load and top weight, and compare early and late switch frequencies on the identical continuous clips for both routers. Include seed 1 rolling videos and prediction examples. Describe all findings as two-seed pilot results.
