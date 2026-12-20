# Task 00219 · Can two specialists recruit a spare for a new world?

**Approved for vm-00204.** Following vm-00203, test whether hunger helps a previously unused third group learn from a new stream without a switch notification. Compare Plain, Hunger and a supplied-label Known control. Two seeds, one partition. No changes based on interim results.

## One starting state per seed

Split all 4,113,348 parameters of Eight, including bias and normalization, randomly into three equal groups (1,371,116 each) using the seed-211 permutation cut into thirds. Each path runs with the other two groups zero. Each group has its own packed parameters and AdamW state, same training objective and rate as vm-00203. Use the same taped Breakout and Discs worlds and seeds as vm-00203. Seed 1 sees Breakout first, seed 2 Discs first, switching every 2k. One newest window of 32 and seven prefix-uniform replay draws per tick from tick 32 onward. Keep the complete history across visits, including mixed windows. Each nonempty group takes one step on its mean joint loss.

Train a common 240k starting state per seed with world labels, A for Breakout and B for Discs. Keep C at its original random weights, no moments, zero steps. This deliberately fixes the old roles to isolate recruitment. Assess whether the narrower paths can forecast both old worlds at all. No claim of discovering the initial roles. Branch from the same checkpoint including all optimizer state and the complete replay history.

## Three continuations of 100k each

Give each continuation another 4k ticks of the old two-world schedule. Then introduce Orbit at tick 244,001. Repeat Orbit, first old world, second old world, each for 2k ticks, for 16 cycles. End at tick 340k with 32k Orbit observations. All worlds pause while absent. All treatments per seed use identical frames and draw origins. No label, timestamp of introduction, world or switch input to either automatic selector. At prediction time use only past observations and keep the chosen path through the rollout.

- **Plain.** On every example, including replay, use the minimum of the three pre-update sums of squared byte errors forecasting the last eight observed frames from the first 24. Ties in A,B,C order. Use the same rule at inference.
- **Hunger.** As Plain, but after 500 ticks without receiving the newest row give the longest idle group up to 100 consecutive newest examples. Break inactivity ties in A,B,C order. End at the first natural newest win, giving it that row. Reset inactivity by actual newest assignments, count idle ticks from the branch, allow only one active guarantee, never force replay. Disable all guarantees in the final 12k ticks (328,001 onward). Keep raw inference throughout.
- **Known.** Use the true world of each example's final frame and at inference, C for Orbit. Continue measuring raw errors on all three paths.

Orbit is a 64 × 64 grayscale field with one bright 9 × 9 square moving at constant angular speed on a circle. Vary centre, phase, direction, rate and radius across training episodes and across unseen copies. No world ID markers. The detector sees predictions only. Verify perfect reconstruction and absence of a target on blank frames. Check copying the last frame and report missing detections.

## Measurements fixed before training

Score the 240k shared state, then 244k (just before Orbit), 246k (first Orbit visit), 262k, 292k, 316k, 328k, 334k and 340k. Use 256 regular origins in each of four open recordings 1001 and 3001–3003. Never open 2001. Score visible target within two pixels at +16, missing counts as failure, plus +8/+32, detection and pixel diagnostics. Use the existing object readers on the old worlds. Measure the share assigned to each path on pure newest and replay windows by visit, forced vs natural choices, optimizer clocks, raw winners and each individual path's score on frozen inputs. Include a comparison video on seed 1 recording 1001. Store binaries outside git.

1. **Recruitment.** On the unaided final 12k require A for Breakout, B for Discs and C for Orbit on at least 95% in every group (world × newest/replay, pure windows) in both seeds. Report alternate mappings descriptively. Count first Orbit visit with at least 95% pure fresh natural C wins and first tested checkpoint with at least 20% +16 Orbit hits for C alone and for the active selector, or never.
2. **Skill and retention.** For each world, equally average recordings and final two checkpoints (334k and 340k) in each seed. Require the automatic selector within three percentage points of Known or better, plus at least 20% ball, 10% food and 20% square. Also require both old scores within three points of the shared 240k state or better. Report changes vs 244k to distinguish the lead-in, plus the original path alone to separate forgetting from bad selection. Flag a weak starting state or a failing Known control separately. Full success needs recruitment and skill in both seeds. Support a Hunger advantage only if it recruits and beats Plain on Orbit by at least three points in each seed without either old score trailing Plain by more than three points. Treat as a pilot. Report results irrespective of outcome.

Audit stream order, replay, restored state, disjointness, choices and clocks independently. Keep the exact code and reproduction commands, write up, review, tag and push on completion. Launch training only after vm-00203 closes.
