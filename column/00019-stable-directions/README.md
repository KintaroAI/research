# 00019 · Which pair directions survive conflicting evidence?

**Complete · 2026-12-27** · Source `c/00019` · [Plan](../tasks/00010-stable-directions.md) · [Model](../dev/stable_directions.py) · [Verification](../dev/verify_stable_directions.py) · [Makefile](Makefile)

**One exception exposed the shortcut.** With a misleading distractor on the fifth
lesson of every block, the learner identified one reliable pair among 15. It solved
all 72 tests of both short and repeated cues from the moment the second table was
available. When the distractor always agreed with the answer in training, the same
learner solved only 24 of 72 on each family. Its live training score was identical.

[Inspect the votes](/home/user/data/research/column/exp_00019/001_directions/comparison.html) · [Recorded choices and counts](/home/user/data/research/column/exp_00019/001_directions/summary.json)

In the viewer, select **No exceptions**. Three new votes overturn the correct
answer on the example at the bottom. Toggle **All 15 pairs** to see the evidence.

## Hypothesis and method

[Column 18](../00018-trace-saturation/README.md) found that counting each order
once handles timing shifts and loses repetition information. Here the learner
compares both orders of every distinct pair. For example, it counts every A that
occurs before each B and every B that occurs before each A. AB has a 1–0 majority for the short cue AB and a 6–2 majority for AAABBA. Both
signal XOR. BA and ABBAAA reverse those majorities and signal XNOR.

**Direction** keeps the sign of each difference, including zero. As with counts and
presence, it selects the closest branch average. **Stable direction** uses the same
features but allows only pairs whose signs have been unanimous within each branch,
nonzero and opposite across branches. Each eligible pair casts one vote for the
branch that agrees with its current direction. Ties go to the older table. Running
sums and visit counts suffice. No stored examples return.

The learner sees six textures, each a 2×2 patch, with no rule labels or marked cues.
After it predicts, the observed output credits the matching table or recruits a spare.
One five-tile lesson row covers every local input pair. We teach five short openings
for one rule, five short ones for the other, then repeat that schedule with repeated
cues. The first rule appears after 1, 2, 3, 4, 5 neutral tiles and the second after
1, 2, 1, 2, 1 among six neutrals. We also train from scratch in reverse rule order.
The distractor after the first neutral is DEF for XOR and FED for XNOR, with its
order reversed on lesson five of each block in the main test.

## Results

Each entry gives joint successes for **short / repeated** cues, out of 72 each.
A success requires both entire outputs to be correct on the same input with matching
timing and distractor. The gate required at least 95% in both families and curricula
after every update from lesson 6 onward. Lesson 10 precedes all repetition training.

| Learner | First rule | Worst, lessons 6–20 | Lesson 10 | Lesson 20 |
|---|---|---:|---:|---:|
| Counts | XOR | 0 / 0 | 0 / 3 | 0 / 0 |
| Counts | XNOR | 0 / 0 | 0 / 21 | 18 / 18 |
| Presence | Either | 0 / 0 | 48 / 0 | 0 / 0 |
| Direction | XOR | 24 / 27 | 24 / 27 | 24 / 27 |
| Direction | XNOR | 24 / 30 | 24 / 36 | 24 / 36 |
| **Stable direction** | **Either** | **72 / 72** | **72 / 72** | **72 / 72** |

Only stable direction passed. The first five lessons already included a contradiction
for each of DE, DF and EF. When the second table appeared at lesson 6, only AB
qualified. Even before training on repetition, that relation transferred immediately.

With **no exceptions**, stable direction scored **24 / 24** at every check from
lesson 6. DE, DF and EF now also qualified. Two of the six distractor permutations
gave the newer table a one-vote advantage. Only there could AB force a tie for the
old rule and a win for the new one. Both streams gave stable direction 18 correct live
forecasts in 19 attempts. The first lesson had no prediction and lesson 6 was wrong.

## Checks and limits

The 72 cases cross four timings, three distractor positions and all six permutations.
Gaps extend to 28 neutral tiles and fall between the Bs for repeated cues. For the
middle distractor we split the full cue region at its midpoint so both rules see it at
the same absolute position. Each table independently solved all 256 eight-tile inputs
at every check after it appeared. The rows therefore share a routing decision.
Identical openings for opposite rules gave 0/72 jointly and 72/144 individually.

Both families deliberately share the same underlying relation. The learner needs clean
consequences and known episode boundaries. A single corrupted cue can permanently
silence a useful pair. A next test could replace unanimity with an estimated reliability
and measure recovery after one such mistake while keeping the distractor.

## Reproduction

Run `make test run verify OUT=/tmp/column19` here with Python 3.10+ and its standard
library on CPU. The [tests](../dev/test_stable_directions.py) include a texture
permutation and the previous controls. The verifier enumerates position pairs, keeps
full histories and uses integer distances to check 73,728 frozen choices, 320 live
decisions, all scores and the data in the [offline viewer](../dev/stable_directions.html.in).
A second run reproduced the JSON and HTML byte for byte.
