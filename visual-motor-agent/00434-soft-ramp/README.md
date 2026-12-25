# vm-00434 · Does a little randomness teach a better detour?

**Complete · 2026-12-25.** Source `exp/vm-00434` · [Plan](../tasks/00449-soft-ramp.md) · [Reproduce](Makefile)

**Mild sampling left a small, narrow change. It missed the generalization target.** With sampling turned off, Mild tied Greedy at 1 of 72 vertical detours after 75k decisions and led 2 to 1 at 100k. Both of Mild's final wins used the same target and obstacle. Greedy kept two more two-target games. Live success was 92.32% for Mild and 92.64% for Greedy.

Temperature 0.01 changed only **44 of 100,000 live commands** relative to Mild's own greedy choice. Just two of 365 live vertical detours included such a change. This was a weak test of exploration during learning, despite a much larger effect on the difficult frozen boards. Both branches used the same moving-teacher rule, so the comparison cannot establish whether the teacher limited generalization.

[Compare the actions](/home/user/data/research/visual-motor-agent/exp_00434/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00434/videos/forecast.mp4) · [Scores](/home/user/data/research/visual-motor-agent/exp_00434/summary.json) · [Sampling probabilities](/home/user/data/research/visual-motor-agent/exp_00434/margins.json)

![Frozen sampling, continued learning and transfer](images/accuracy.png)

## Does sampling help immediately?

With the final vm-00432 Ramp and Mean students frozen, we used the same 480 detour layouts and four post-click contexts per layout as [vm-00433](../00433-detour-context/README.md). Each input gets four random sequences shared across students and visit conditions. Each trial lasts at most 12 decisions. A changed command differs from the greedy choice at the same state along the sampled path. Greedy counts repeat each matching deterministic trial four times. These 30,720 sampled trials reuse the same layouts and contexts. They do not represent independent learners.

| Student and visit rule | Reserved vertical out of 1,152 | Gained / lost | Commands changed on those trials | Reserved horizontal out of 1,152 |
|---|---:|---:|---:|---:|
| Ramp without visits | 0 → 0 | 0 / 0 | 117 of 13,824 | 1,152 → 1,152 |
| Ramp with visits | 88 → 102 | 31 / 17 | 995 of 13,653 | 1,152 → 1,152 |
| Mean without visits | 136 → 138 | 4 / 2 | 39 of 13,304 | 1,060 → 1,068 |
| Mean with visits | 368 → 349 | 2 / 21 | 696 of 12,622 | 1,060 → 1,068 |

With visits, Ramp gained 1.22 percentage points on reserved vertical detours. Its four sequences gave 22, 26, 32 and 22 wins against 22 greedy wins each. Mean lost 1.65 points on the same comparison. Ramp without visits changed 117 commands and still never finished. On familiar boards all net changes were at most one trial in 2,688 per student, axis and visit condition.

| Student and visit rule | Familiar vertical out of 2,688 | Familiar horizontal out of 2,688 |
|---|---:|---:|
| Ramp without visits | 2,176 → 2,176 | 2,640 → 2,640 |
| Ramp with visits | 2,176 → 2,177 | 2,672 → 2,672 |
| Mean without visits | 1,248 → 1,247 | 2,544 → 2,544 |
| Mean with visits | 1,312 → 1,311 | 2,544 → 2,544 |

## What the students learned from

We resumed one Ramp student after 500k demonstrations and 500k autonomous decisions. Both branches started five moves into the same unfinished attempt with cursor and target on cell 1 and obstacle on cell 26. We restored the game generator by advancing only the simulator through the saved commands. There were no learning updates on that history. Recent frames, lighting, fading visits, student, moving teacher, Adam moments and clock all carry across the boundary.

Both students predict the next command squares from 24 frames. A command's score is its predicted brightness across four frames. During live play both subtract the usual penalty for known successors, 0.18 per visit with a four-decision half-life. Greedy chooses the maximum. Mild draws a command from the softmax of those adjusted scores divided by 0.01. The fixed sampling seed is 44901. This temperature applies to predicted square brightness, which has a different scale from language-model logits. Visits and sampling can each change a move.

The simulator executes the chosen command. Both students see that command with noisy lighting and the resulting board. Each receives one full Adam update per decision at 0.000003 with the existing teacher disagreement penalty of 0.571546. The teacher moves 0.0001 toward the updated student each step. No teacher selects moves. Shared vision stays frozen. Each branch ends at update 1,100,000. One pair of branches can give a practical indication of effect size, with no estimate of variation across training seeds.

## Autonomous play

At decision 738 both students saw the same state and would have moved up. Mild sampled a misplaced click. The next board and predictions diverged at 739. The branches start with matched random generators, but actions change the pace and content of subsequent practice. Each success rate counts the attempts resolved in that interval. Overall counts include the attempt carried over from the parent, and both branches end with one move in a new unfinished attempt.

| Measure | Greedy | Mild |
|---|---:|---:|
| Successful clicks overall | 13,176 / 14,223 (92.64%) | 13,108 / 14,199 (92.32%) |
| Final 10k decisions | 1,338 / 1,433 (93.37%) | 1,308 / 1,423 (91.92%) |
| Familiar vertical detours | 291 / 361 | 293 / 365 |
| Familiar horizontal detours | 376 / 380 | 372 / 377 |
| Visits changed the top command | 237 | 256 |
| Sampling then changed the command | 0 | 44 |
| Executed command differed from raw proposal | 237 | 272 |
| Click away from target | 98 | 131 |

Mild trailed by 0.32 percentage points overall and 1.45 points in the last 10k. Neither reached the five-point warning threshold. Of its 44 sampling changes, six restored the raw proposal, 16 overrode a visit-adjusted move with a third choice, and 22 occurred without a visit override. Nine came directly after a collision. Two resolved vertical attempts contained a sampling change and one succeeded. No resolved horizontal detour contained one.

**How random was 0.01?** A descriptive check of the saved brightness scores helps explain the small effect. The median lead of Mild's best adjusted command over its runner-up was 0.262, about 26 times the temperature. On only 341 of 100,000 decisions did the other four commands together have even a 1% chance. All 44 changes occurred on those decisions. The per-step probabilities of deviating sum to 53.44 along Mild's recorded path. This is a description of the visited states. Sampling a new trajectory would change those states. In the frozen pilot with visits, 995 of 13,653 decisions on reserved vertical boards changed (7.29%). Those boards never appear in live training.

## Transfer without assistance

Every cell shows **Greedy / Mild**. Each test freezes the student and removes sampling, the visit rule and the teacher. The original open tests use 8-bit commands, with 12 moves per target including the click. The paired test requires both versions of a diagonal pair solved in three moves each. Horizontal and vertical detours are subsets of the 360 obstacle games.

| Additional decisions | Two targets of 180 | Obstacles of 360 | Horizontal of 72 | Vertical of 72 | Pairs of 36 |
|---:|---:|---:|---:|---:|---:|
| 0 | 176 / 176 | 132 / 132 | 72 / 72 | 0 / 0 | 0 / 0 |
| 500 | 176 / 176 | 130 / 130 | 71 / 71 | 0 / 0 | 0 / 0 |
| 3,000 | 176 / 176 | 130 / 132 | 72 / 72 | 1 / 0 | 0 / 0 |
| 6,000 | 176 / 176 | 129 / 135 | 72 / 72 | 0 / 1 | 0 / 0 |
| 12,000 | 176 / 176 | 130 / 130 | 72 / 72 | 1 / 1 | 0 / 0 |
| 25,000 | 176 / 176 | 132 / 123 | 68 / 66 | 0 / 2 | 0 / 0 |
| 50,000 | 176 / 176 | 134 / 129 | 70 / 70 | 2 / 3 | 1 / 1 |
| 75,000 | 176 / 176 | 138 / 133 | 72 / 72 | 1 / 1 | 2 / 1 |
| 100,000 | 176 / 174 | 129 / 131 | 72 / 72 | 1 / 2 | 1 / 1 |

The criterion required at least 12 extra vertical wins for Mild at both 75k and 100k, with at most nine fewer two-target games and six fewer horizontal wins. The retention limits held. Vertical gains were zero and one respectively.

At 75k the students won different vertical boards. Greedy's win stayed the same at 100k. Mild kept its win and added a second with a different starting cursor on the same line. Numbering cells from zero in row order, Mild solved starts 5 and 11 with target 23 and block 17. Greedy solved start 35 with target 5 and block 11. On all 360 obstacle games at 100k, Mild gained ten wins over Greedy and lost eight. Relative to the initial 132 wins, Greedy gained seven and lost ten, while Mild gained nine and lost ten. The same 176 two-target games survived in Greedy. Mild lost two and gained none.

## Final matched grid

Each student gets the original post-click histories from vm-00433. All choices are greedy, with visits toggled and unrounded brightness as in the pilot. The last column counts wins that Mild gained or lost relative to Greedy on the same input.

| Detours | Visits | Trials | Initial Ramp | Greedy | Mild | Gained / lost |
|---|---|---:|---:|---:|---:|---:|
| Vertical · reserved | No | 288 | 0 | 0 | 8 | 8 / 0 |
| Vertical · reserved | Yes | 288 | 22 | 44 | 33 | 7 / 18 |
| Vertical · familiar | No | 672 | 544 | 548 | 520 | 0 / 28 |
| Vertical · familiar | Yes | 672 | 544 | 548 | 524 | 0 / 24 |
| Horizontal · reserved | No | 288 | 288 | 288 | 288 | 0 / 0 |
| Horizontal · reserved | Yes | 288 | 288 | 288 | 288 | 0 / 0 |
| Horizontal · familiar | No | 672 | 660 | 660 | 660 | 0 / 0 |
| Horizontal · familiar | Yes | 672 | 668 | 668 | 666 | 0 / 2 |

Without visits, Mild's eight reserved vertical wins came on just three layouts (four, three and one contexts). It lost 28 familiar vertical wins relative to Greedy and gained none there. With visits, both students improved on the starting Ramp's reserved vertical count. Greedy improved more. Across conditions we see a few changed routes and little evidence for a reusable vertical strategy. These open boards have been inspected repeatedly, the contexts are dependent, and the real streams diverged. The test leaves stronger or more targeted exploration open.

## Verification and reproduction

Use the vm-00222, vm-00432 and vm-00433 data archives and a fresh output directory. From this directory on the RTX 3090, the following also trains the two continuations.

```sh
export OUT="$(mktemp -d)"
make test run
```

The initial launcher stopped on decision six because CUDA graph capture required a non-default stream. We corrected the launcher and restarted both branches from the original checkpoint. No partial continuation was used. The verifier checked initial equality, simulator state, lighting, command choices, shared history through the first differing action, snapshot integrity and all recorded outcomes. GPU checks replayed the first 20 updates and the last one, compared teacher and Adam state at boundaries, and checked forecasts at intermediate checkpoints. The grid audits checked 64 pilot and 64 final forecasts on CPU. All brightest commands agreed, with maximum absolute score difference below 0.0011. The browser check covered 192 counts and 122 boards. The video check covered 156 rendered boards. The closed exam remained sealed.

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00434/tag-verification.log) passed 292 tests, the action audits and sampled optimizer checks. Starting with saved trajectories and checkpoints, it reproduced all forecasts, scores, graphics, HTML and video byte for byte. This verification did not repeat the full training.

## Next

I would test whether simulator-checked practice can produce successful alternatives on difficult training layouts. The frozen pilot suggests visits and sampling can work together on some boards. During ordinary play, most observations gave sampling little opportunity to do anything. A frozen search check would tell us how much useful experience the model can generate before we spend another training budget.

### Proposed follow-up · Simulator-checked dreams

The model would choose commands on imagined starting boards. The simulator would execute each command and supply the next image. This gives a correct transition even when a move is blocked. A transition alone cannot tell the learner whether the command was useful. I would keep the source of outcomes separate from the choice of which trajectories to imitate.

1. Start from the same original Ramp checkpoint. Use a private copy of the game, independent random draws and a separate 24-frame history. Generate fresh, legal layouts from the **training** combinations, with equal numbers of vertical and horizontal detours. Exclude every reserved target and obstacle combination, including shifts or reflections that would create one. Keep the ordinary real game, visit memory and future random draws untouched.
2. Ask the current student for commands. At the first blocked move or repeated board, copy the current simulated board, frame history, visit memory and elapsed decision count. Try up to four alternatives from the student’s predicted scores alongside the ordinary continuation. Let each copy evolve independently with the same remaining budget. Supply the actually executed square and the board rendered by the simulator at each step. Stop at a successful click or the original 12-decision limit. Count a rescue only when the ordinary continuation fails and a sampled branch succeeds. Count unique proposals, completions and simulator calls per rescue. No shortest-path labels or test feedback.
3. First do a frozen feasibility check, with no parameter updates. If the student almost never produces an alternative successful trajectory on difficult **familiar** boards, improve proposal diversity before training. A failed search is a useful negative result. Training on every failed action could reinforce getting stuck.
4. If useful alternatives exist, compare two copies at equal real decisions, student updates, teacher updates and optimization settings. At a scheduled extra update the dream arm learns from a transition on a successful simulated detour. Its control gets the same extra update on the latest real transition. Skip both extra updates when search produces no success. Keep simulated histories separate from real input and discard them after the update. This compares a success-selected practice package with added ordinary practice. A later control with unselected simulated transitions could separate the effects of synthetic coverage and success filtering.
5. Test both greedily on the open boards with no search, teacher, visit rule, sampling or learning. Reuse the vertical, horizontal, empty-board retention and live criteria of vm-00434. Record simulator cost separately. A gain only with search running would be planning assistance. A gain that survives removal would be evidence of learning. The closed exam stays sealed.

This is a design for the next experiment. No dream rollouts or dream updates were used in vm-00434.
