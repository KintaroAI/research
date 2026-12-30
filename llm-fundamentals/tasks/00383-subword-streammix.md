# F395 · Do two-view predictions transfer across interruptions?

[F392](../00392-subword-donor/README.md) found that revising the
weights of two predictions improved the result of learned search
over literal retrieval at a fixed interruption length. Repeat the
comparison on [F389](../00389-subword-streambank/README.md)'s
rolling banks at three unannounced gaps. Distinguish the advantage
of choosing a passage from the advantage of mixing its prediction
with a second view. Reuse open text. No fitting, parameter choices,
new GPU evaluations or closed exam access.

## Frozen inputs

Wait for F389 verification. Pin the published F389 source and
checked outputs. For every rotation, wave and bank recover the
original query, the selected passage, acceptance and the 32
per-target costs from the frozen F258 reader. Use Two for **Tree**
and Rare2 for **Rare**. Each has its own acceptance decision,
calibrated at gap 96. Hold both winning passages and both decisions
fixed. There is no use of the competing record after selection.

Keep all three F389 replays isolated, scoring a wave separately
before joining by story. In each replay one of the two banks lacks
the passage. Gaps are 0, 32 and 96 subwords within each original
story. Independent of that gap, questions occur either immediately
after the writing wave or two waves later. No gap, age, address,
bank label or later target enters the mixture. Every trial starts
with fresh weights.

## The same three policies on both searches

Apply [F391](../00391-subword-hedge/README.md)'s rules to the
probability of each true next subword, before updating any weights.

* **Hard** keeps the winning passage if accepted and uses only the
  recent text otherwise. Match all F389 deployed costs exactly.
* **Half** gives an accepted winner and recent text equal weight
  on each prediction. A declined winner gets zero weight. No
  updates.
* **Soft** starts the passage at 75% if accepted and 6.25% if
  declined. Give the remaining weight to the recent text. After
  predicting, multiply each weight by the probability its view
  gave the newly observed answer and normalize. Use both views
  on every trial. No output is fed to the reader as a target.

Exactly recover F392's Tree and Rare mean gains on its original
data before using these policies. Verify F389 checksums, schedule,
paired cases, source availability and Hard costs for every token
of all 23,040 trials. Check normalized toy distributions, future
disturbance, ordering, reset, identical views, exact sequence
probabilities and registered boundaries. Stop for any mismatch,
nonfinite score or stage exceeding 15 minutes.

## Separate questions

Use positive differences for savings in bits per new subword,
with the recent text alone as the common baseline. Reproduce the
following tests for **each gap**. Report the primary and secondary
decisions separately. All three gaps must pass to claim transfer
for a given question. One point miss is negative. If all point
criteria pass but any interval misses, call it inconclusive.

1. **Primary.** Does Tree Soft beat Rare Soft? Repeat F392's
   literal comparison. Require a positive gain on present trials
   and a gain of at least −0.001 on missing trials, with lower
   paired 95% bounds above zero and −0.001 respectively.
2. **Secondary.** Does Soft improve on Hard for the same Tree
   winner and decision? Require positive gains and positive lower
   bounds with the source present and missing separately.

For each gap include all six means, acceptance and decline
contributions, final view weights, and the change in Tree's lead
over Rare when replacing Hard with Soft. Report Tree Half versus
Hard and Soft versus Half, and separate the two writing delays.
Do not use these descriptive contrasts to replace a missed test.

Use 5,000 paired bootstrap draws of the 3,840 stories with seed
3951, keeping every gap, every method and both bank trials of a
story together. Hold fitted choices, schedules and banks fixed.
The observations across gaps are paired. No independent replication
claim or averaging across gaps to pass. Check the upper bound on
total excess bits for Soft relative to Suffix using its starting
weight on Suffix. Compare logical reader costs including both
views, with 920 common pricing and reference positions, 191 for
the passage view and 127 for Suffix whenever used. Search and
rebuild costs remain those of F389. Reproduce the outputs and
independently recalculate priors, per-token probabilities, posterior
updates from prefix likelihoods, positions, savings, intervals
and decisions on CPU.
