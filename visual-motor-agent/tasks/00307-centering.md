# Task 00307 · Can removing persistent activity improve recruitment?

The first D example easily matched a slot that had only seen A in [task 00305](00305-spread.md). Many channels may reflect the same stationary scene in both rules. Does comparing changes in activity help distinguish them, without running any of the competing predictors or extending the observation window?

## Comparison

Keep the frozen encoder, 24 observed frames, same unit norm lagged channel products, Spread recruitment rule and no teacher or weight updates. Vary only which baseline is subtracted before calculating the products.

- **Global** subtracts each channel's mean across all six clips and 16 locations, as in task 00305.
- **Local** subtracts each channel's six-clip mean separately at each location. This is the primary candidate.
- **Delta** subtracts each location's previous activity in that channel, leaving five consecutive differences and four adjacent pairs. This is an exploratory check on sensitivity to the definition of change.

Test the same 1,632 episodes in each of the twelve order and start conditions, without changing the control thresholds. Use the same tie rule, best one-to-one scoring assignment, visit ends, error-run lengths and open classifications. Reproduce all Global decisions and scores against task 00305, check inputs and changed keys with a separate calculation and verify that no assignment depends on later inputs. Report any failure or low-variation inputs. If the changed key has exactly zero length, retain the Global key for that observation and count the fallback. Keep the closed exam unopened.

## Decision

Use the original requirements in every condition. Writer assignment accuracy must reach 99%, the longest error run at most two episodes and open classification at least 95% for each skill at the end. Require all twelve passes and no falls from a pass to a failure for order robustness. Distinguish recovering A-first orders from splitting the broad initial A group or motion into multiple slots. Report successful controls and failed proposals. The data are reused and the scores are about assignment. If one representation passes, require fresh episodes and actual learning before drawing conclusions about retention.
