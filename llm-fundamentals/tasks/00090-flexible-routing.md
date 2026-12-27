# F00102 · Open a second branch when the first choice is uncertain

**Approved 27 December 2026.** [F101](../00101-frozen-tree/README.md) found that the
closest quarter of frozen parent decisions contained 83/103 and 69/91 source
mistakes. The two detectors alone cost two Transformer forecasts. Can a small
table narrow the choice to two children and spend two more forecasts selectively?

## Fixed evidence

Freeze F101's final Tree and Flat models and the F64 originals, seed 2701, orders
SG on GPU 0 and GS on GPU 1. No Transformer updates or closed exam. Fit the cheap
selector only from F101's first 3,072 **training prefixes** and their recorded
frozen parent choices. Reserve the remaining 1,024 training prefixes to set cutoffs
without their labels. No source IDs, suffixes, spelling labels or test statistics
enter the selector. Predict the parent from the first 32 observed transitions.
Within the allowed set, lowest cumulative loss on those same 32 targets wins.
First index wins a tie. Score the following 96 targets in bits per character.

Fit a conditional character table per parent. Smooth bigrams with half a count per
symbol, trigrams with eight virtual counts distributed as the bigram. Use the
bigram for the first target and the trigram thereafter. Prefer lower loss.
These strengths are pilot choices. Freeze two uncertainty thresholds at the
25th and 50th percentiles of the absolute gap in mean prefix losses on calibration
rows (linear interpolation, expand on ties). The first tries F101's uncertain
quarter. The second allows more uncertainty for a much cheaper classifier.

Use 512 new base excerpts per source, both ordinary and i/o spelling of each,
with F101's disjointness checks against both generations. Draw new Gutenberg 100
windows from the same nonoverlapping grid and distinct GPT-4 data03 stories
from record 55,000 onwards, seed 2925. Also test the two F64 end probes of
256 each with no updates. New tests and retention are separate.

## Controls and decisions

- Compare the cheap table always choosing a pair, then opening **all four**
  on uncertain prefixes. Compare with the exact expectation of uniformly
  spending the same number of openings within the new set and within each
  old probe. This controls for extra computation. No random mask uses outcomes.
- Compare with Free (same children always competing), Flat (separate directly
  trained children), and F101's frozen parent tree. Apply both uncertainty
  rules to those full parents as a cost diagnostic using their own training
  calibration margins. Include the original frozen pair as a retention reference.
- Audit all candidate scores, then execute actual conditional routing for the
  cheap policies and Free, including prefix-only selection and one winner for
  the continuation. Report candidates, target counts, table storage, actual
  timing and extra audit work separately. At two levels full parents plus
  four children can exceed the cost of Free.

At the fixed 4,096-update checkpoints, require the **same** cheap threshold
in both orders to beat its hard choice and matched random expectation on mean
new suffix loss, stay within F101's 0.03 of both Free and Flat overall and
within 0.03 of Frozen and Free on each old probe. Require at most 3.2 mean
Transformer candidates on new tests (at least 20% fewer prefix forecasts than
Free, allowing 10 percentage points above half the rows opening). Report each
condition, harmful switches, coverage and residual cost. Prefer the cheaper
passing option. No post-test threshold adjustment. If no openings change a
decision the targeting test is inconclusive. Stop for mismatched inputs, mutable
weights, nonfinite losses or leakage. The experiment does not train deeper
trees, remove nodes or share weights.
