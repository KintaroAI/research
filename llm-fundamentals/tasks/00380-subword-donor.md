# F392 · Do the actual words in a memory help a probability mixture?

[F391](../00391-subword-hedge/README.md) kept a second view of the
recent text available. Even when the correct passage was missing,
some mixtures seemed to help. A longer input, variety in prediction
or a matched passage could all contribute. Keep the frozen reader,
the acceptance decision and the additional 64-ID input length fixed.
Replace only the content. Include the literal retriever at equal
logical reader budget.

## Data and reader

Use F386's 3,840 open questions, two 24,576-record banks and archived
Two and Rare2 selections. Keep the original 96-ID hidden interval,
96-ID query and 32-ID continuation revealed one target at a time.
Recover all frozen Two and Rare2 winner probabilities and suffix
probabilities directly from the F258 checkpoint. Require exact
agreement with the saved traces. Use F391's chosen probabilities
for the learned tree only as replay checks.

The **primary policy** is Soft from F391, now specified in advance
of seeing the controls. Begin with 75% weight on an accepted passage
and 6.25% on a declined one. Give the rest to recent text alone.
Reweight the two views by their likelihoods of each actual answer
only after observing that answer. Also evaluate Half and Hard for
diagnosis. Hold original Two decisions fixed across all controls.

* **Tree** uses the Two winner intact.
* **Swap** permutes those same winning addresses among queries
  within bank and acceptance group. For each group in bank order,
  declined first, draw NumPy PCG64 permutations from seed 3921
  until no query keeps its own winner or receives its true source.
  Allow 10,000 tries. This offline control uses source identity only
  to exclude accidental matches and is unavailable to a live agent.
* **Fill** assigns each story one randomly chosen shared distractor,
  without replacement using seed 3922, the same in both banks.
* **Rotate** exchanges the first and second halves of the Tree
  passage, leaving all the words present in subword form. This
  changes positions and introduces an artificial join.
* **Rare** uses the Rare2 winner and its own acceptance. This
  compares complete rules, including selection and prior assignment.

Use the first 32 archived trials only to match previous logits
through their observed target probabilities, check the source,
the observed-prefix timing and the sequence identity. Check the
controls' construction without scoring them. The 3,840 questions
have been used before. No training, tuning or exam access.

## Tests

To attribute useful **present** savings to retrieval, require
Tree Soft to beat both Swap and Fill Soft by at least .005 bits
per new subword. For the separate **missing** result require at
least .0005 bits versus each on trials without the source. Both
tests require lower paired 95% bounds on their gains above zero.
Report both decisions separately, with present primary. Also test
whether Tree Soft saves more than Rare Soft with the source present
while losing at most .001 when missing, including the lower bounds
above zero and −.001 respectively. A point miss is negative, a
bound miss alone inconclusive. Do not use alternative policies to pass.

Include all means for present and missing and the effects of
rotation. Report savings by accept and reject as contributions
to the full panel. Use 5,000 paired bootstrap resamples by story
with seed 3923 keeping all choices, controls and banks fixed.
Do not infer significance across the training process or across
alternative permutations. Replay from weights and independently
recount selections, controls, probabilities, intervals and decisions
on CPU using the archived outputs. Stop on mismatches. Allow 30
minutes per stage on GPU 1 subject to the campaign clock.
