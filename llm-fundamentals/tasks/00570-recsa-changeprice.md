# F582 · Does a learned change detector identify early return opportunities?

[F581](../00581-recsa-alarm/README.md)'s brief suffix exception
did not rescue enough of the lost value from a returning story.
Test whether a change detector can combine several cheap signs of
a return. Keep F579's downstream policies, release clocks, prior
weights and evaluation frozen. No new LM passes or closed exam.

## Train before looking at later outcomes

Use saved F564 and F567 local prices only to fit and calibrate.
Use F564 Interrupted's 2,048 open windows as positives and
negatives. A block start is positive when it falls in the first
128 positions since the actual return, using the saved story
end minus the saved remaining story length. Use all F564 Intact
and the first 992 F567 Stories windows as negatives. Skip the
next 32 Stories windows before calibration. No Removed fitting.
Select only Original permissions not already covered by Four.
Do not feed timing, story position, identity, phase, matches,
retrieved text or passage scores into the detector.

At each decision the previous 32 observed tokens have prices
from Local512, Local96 and Local32. On the very first decision
use only V512 and V96 for the preceding visible prompt, filling
the unavailable third channel with V96. Keep the original
eligibility and Four tests. Fit **Detect** on these three price
channels and three signed differences (long minus short). For
each channel take the mean, population standard deviation,
maximum and minimum on suffixes of lengths 4, 8, 16 and 32.
Add the maximum suffix sum per channel. Fit the F537 logistic
rule with standardized features, equal weight per class,
unpenalized intercept and .01 coefficient penalty. No sweep.

Use the **last 1,024 F567 Stories windows** to freeze a scalar
cutoff for each rule. Spend at most floor(20% of all Original
calls), including preserved Four calls. Among remaining Original
permissions admit the highest detector scores fitting this budget.
Use the first excluded score as cutoff with strict greater-than,
so ties can underspend. Apply these cutoffs unchanged, online
without quotas or other windows, to F579. Include simple controls
at identical calibration budget. **Peak** takes the largest
Local512 surprise on the last block. **Total** takes the sum.
**Suffix20** takes F581's best suffix advantage of Local96 over
Local512. Also reproduce Original, Four, Never and F581 Suffix,
Lower and HalfBit as archive controls.

## Fixed transfer

Use F579's 1,536 Interrupted, Removed and Intact triplets.
Report the first 32 positions and each subsequent quarter of the
128-token return, harms, contact, full window calls and coverage.
These open stories have been used in development. F567 Stories
and F579 share F257's report stream at different positions.
Verify history separation including the earlier F579 pilot and
the 32-window calibration gap. F564 story windows are open and
curated, with other filler. Do not claim corpus independence.
This tests a new rule on a reused probe. No F579 fitting or
tuning, new neural weights, independent generalization or timing.

## Decision

Use F581's paired 5,000 circular bootstrap draws of 64-window
blocks with seed 5792. For Detect require .005 bits per target
over Never on Interrupted and .005 after subtracting the same
gain on Removed, both with positive lower endpoints. Require a
positive Original specific gain and a positive improvement in
specific gain over Four, including lower bounds. Retain at
least 80% of Original's specific gain. On Intact spend at most
25% of Original's full-window calls and allow at most .002 extra
bits per target over Anchor. Require nonnegative lower endpoints
on these last three margins. Point failure is negative, bound
failure alone inconclusive. Apply the same tests to controls
descriptively. Report paired advantages over equal-budget controls.

Check saved path hashes, valid training labels, causal clocks
and future perturbation, planted alarms, known regression,
threshold ties and original forecasts. Repeat in a fresh process.
Independently verify features, logistic optimum, calibration,
decisions, joint probabilities, paired intervals and judgments.
