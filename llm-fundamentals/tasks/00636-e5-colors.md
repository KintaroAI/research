# F648 · Keep the people and vary the box color during training

[F646](../00646-e5-acquire/README.md) first passed at 1,024 updates
on red, but solved no panel on the remaining colors at that checkpoint.
Change only how colors enter those same eight pairs. Use the identical
teacher archive, training questions, projection, initialization seed,
unrestricted readout, KL, AdamW, clipping and 1,024 updates of 32. Use
the earlier verified red run as the matched control. One RTX 3090, 20
minutes. No evaluation questions, new people, scaling or closed exam.

## Schedule

Within an update retain F646's eight independent pair groups. Each
has both verbs and both actor orders. Use the same role assignment
(step + group index) mod 2, starting at step zero. Set color index to
(floor(step / 2) + floor(group index / 2)) mod 4, in the fixed order
red, blue, green, yellow. Each pair gets the two questions for a color
on consecutive updates and all four colors in eight updates. Each step
contains all four colors with both roles. Over training every combination
appears 128 times. Red-only training reused its 64 requests 512 times
each. White, black, orange and pink never contribute gradients here.

Verify the F646 archive, optimizer configuration, initial weights and
untrained predictions. Load its final checkpoint and require exact
replay on all eight colors. Check the complete schedule and direction
controls. For each of the 512 queries verify the teacher is correct,
the cached targets match direct ID scores, and a reversed address
is wrong. Confirm synthetic ties, collapsed orders and panel scoring.
No training after any failed prerequisite. Save all scheduled request
IDs, top two predictions at fixed checkpoints and final weights.

## Decision

Evaluate the full grid at start, 128, 256, 512, 768 and 1,024 updates.
Show performance by color, in total on the four training colors, and
on the same four unused colors for both conditions. Use untied exact
answer accuracy, correct reversal and role pairs, and complete panels
requiring all eight answers. Verify final predictions on checkpoint reload.

To pass, at **both** 768 and 1,024 the varied fit must pass F646's
original red acquisition gate (48/64, 9/16 per cell, one panel,
lower loss than initialization). On the four unused colors it must
recover at least 128 of 256 answers, beat red-only on individual
answers, and gain at least four net complete panels of 32. Require
newly solved panels across at least three name pairs and two colors at each of the last two checkpoints. Collapsing
order must solve zero panels. Report tradeoffs on red and individual
color counts even on failure. This is a small diagnostic with one
initialization, known names and normalization estimated from the
full training bank. No claim on unseen pairs or general language.
