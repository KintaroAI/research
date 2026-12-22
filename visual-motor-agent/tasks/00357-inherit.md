# Task 00357 · Which part of D should a newly recruited specialist inherit?

[vm-00340](../00340-repack/README.md) reached 80.84% on paired D+F conflicts by tick 500. Does that depend on the D specialist's values, its optimizer history, or neither? Run a matched acquisition test over the first 6k ticks only. Preserve the closed exam.

## One intervention with two contrasts

Use the exact opening, observations, proposals, updates, memory limit and selection of a parent from vm-00340. Repeat the original arm Full. In Values copy the same parent values and zero both new AdamW moments and the new step count. In Base keep those zeros and initialize the new private vector from the frozen vm-00241 reference. Full versus Values isolates optimizer inheritance as a bundle. Values versus Base isolates the starting values. Do not change the parent, other stored specialists, key policy, optimizer settings, query reader or block confirmation. Freeze vision and the shared matrices. No rehearsal, access to future windows or training from evaluation boards.

## Decisions

Measure at 0, 44, 64, 100, 150, 250, 500, 1k, 3k and 6k, with tick 44 including the first new update. Score both live and permanently retained values. Use paired D+F on the 2,688 changed cells as primary, F on the unchanged cells and all other open worlds as diagnostics. Report first observed 60% joint crossing, and distinguish routing failures from failure to learn a mapping. A five point gain or loss in committed paired accuracy at tick 250 counts as a material early effect. Report all differences even below that threshold. Require at least 60% paired D+F at 6k, no more than two points lost on D conflict and the previous A+D, D, E, food and paddle floors at 6k. Stop there. Verify Full against vm-00340 at common times, compare every routing choice and write, verify the initialization of all arms, check prediction scores and absence of changes to the wrong weights. This is one parent and one close variant with their known order.
