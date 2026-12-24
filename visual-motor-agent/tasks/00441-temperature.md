# Task 00441 · Does sampling help Explorer learn routes?

Start three fresh 100,000-decision continuations at the exact vm-00423 visible-practice checkpoint, with the same Adam state, frozen vision, action feedback, eligibility trace and exploration rule as vm-00425 Trace. Reuse the saved deterministic Trace run. Change only action selection during live play. No replay, extra training, distance guidance or switch to a new teacher. No closed exam.

Score each of U, D, L, R, Click by its mean predicted square brightness across four frames minus the existing fading familiarity penalty. Sample from the softmax of those scores divided by temperature using one uniform draw per decision in that command order. Use the same independent draws in all three runs (seed 44101) and the old layout and light seeds. Execute and learn from the sampled action and real outcome. Record both the brightest command and the greedy choice after the penalty.

- **Low** uses 0.03. **Medium** uses 0.05.
- **Adaptive** starts each target at 0.01. A return to a previously visited board on this attempt raises the next temperature by 0.02 up to 0.05. An unfamiliar outcome lowers it by 0.01 down to 0.01. Use integer hundredths. A new target or timeout resets it.

## Criteria fixed before training

Compare each schedule with Trace on the same tests as vm-00425. During play seek five percentage points more hits per resolved attempt over the whole stream. Report actual sampling frequencies separately from the familiarity rule, repeats after a collision, credit assignment, wrong clicks, collisions, timeouts and successful targets per 100,000 decisions. The two agents can see different future games after a different move.

At 0, 500, 3k, 6k, 12k, 25k, 50k, 75k and 100k freeze learning and disable sampling and familiarity. At both 75k and 100k require 18 more obstacle games out of 360, no fewer forced detours out of 144, and no more than nine fewer complete empty-board games out of 180. Check the earlier goals of 18/36 three-turn pairs and 144/180 empty games at both late checks. Compare recovered routes, directions, stability across the late checkpoints and opportunities to click. One seed. Verify the initial states, action draws, trace and feedback, rerun the tests from tagged code and archive outputs.
