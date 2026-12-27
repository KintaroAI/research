# 00047 · Can neighboring letters tell us when to branch?

**2026-12-27** · [F00060](../00060-transition-alarm/README.md)

F00055 missed both changes with a scalar surprise threshold. In F00058
a faster start made the first skill stronger and detected GS, but the
Shakespeare to stories change still failed. The prediction cost of
stories can be low even when the patterns are different. Test a separate
input detector before involving the GPU.

## When does a fast local learner beat its teacher?

Each character has 27 possible successors. Count observed transitions
within each 128-target excerpt. Fit a slow conditional distribution from
all earlier excerpts, adding 0.5 to each cell. After the first 128 rows,
launch a faster copy with **512 total virtual transitions** distributed
like the slow joint histogram. It begins at exactly the slow conditional
probabilities. Update both tables only after forecasting the full excerpt.

Give a copy a lifetime of 16 excerpts. Sum the number of bits it saves
over the slow forecast from birth. A second lane does the same eight
updates out of phase. A copy has to earn more than 64 bits from preceding
forecasts to signal a new skill. Both lanes use the same threshold. No
search over windows, strength or threshold. Keep the slow counts forever.
No text replay, source labels or timing of true changes. Only the first
crossing counts. The bit budget is an engineering choice without a formal
false alarm guarantee.

## Stages

1. Take the first F00055 pass on Shakespeare or TinyStories. Stop the
   study if either has any false alarm during 6,144 excerpts, or if
   either switch is missed in the next 32 excerpts. Compare with the two
   original F00055 scalar alarm results. Show trajectories on both orders.
2. If successful, require both directions on independent permutations
   with seeds 2751 and 2752 for S and G. Move the change across all 16
   possible phases by cutting 0 through 15 rows from the end of the
   initial phase. Any early alarm or delay over 32 fails the whole stage.
3. If both pass, report the costs of two distribution changes as stress
   tests. Put the original S and G excerpts back in document order and
   apply the same timing tests. Also compare G and H, two sources of
   TinyStories, in both directions under the original first shuffles.
   These story sources could share a learner in F00034, so report
   recruitment on them as possible overuse of storage. Do not tune.

In every measured schedule keep the entire trace through 32 new rows
for analysis. The detector never uses the reported split for forecasts.
Require the decision on every prefix to agree with a second implementation,
including causal update order, aligned 128-character contexts and timing.
Rebuild from scratch and verify the stored trajectories. Report memory,
false alarms, delay and failures. Only stages 1 and 2 qualify this rule
for a shuffled online trial. Detecting a change alone cannot justify
allocating weights to it. No new neural training in this study.
