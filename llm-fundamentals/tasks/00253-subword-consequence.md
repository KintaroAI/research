# F265 · Does predicting a consequence improve which detail we open?

[F259](../00259-subword-slots/README.md) recovered 97.96% of eight-ID spans with Vector. [F260](../00260-subword-events/README.md) recovered every transfer, yet selected the reversed event on all 4,216 opposite-order comparisons. Freeze that exact writer and reader. Change only what a small retrieval key is trained to predict. As in [F218](../00218-summary-detail/README.md), pass only the chosen address to the final reader.

## Two matched fits

Build a tiny world where a transfer is followed by returning the object. Cross all four F260 frames and both directions for every unordered pair and object. For example, after either “Then Ben handed the pen to Sue.” or “Then Sue got the pen from Ben.” the next observation is “Later Sue passed the pen to Ben.”

* **Consequence** predicts the frozen Vector message of the next observation. The current holder passes the object back to its previous owner.
* **Order** predicts the same future template with first-mentioned actor passing to last-mentioned actor. Each group has the same two possible target strings, each repeated four times in each arm. Only the source-to-target correspondence changes. Assert this and exactly four differing labels per group.

Give the learner no roles, verb IDs outside the message, pair labels, candidates or contrastive loss. These simulated consequences supply indirect role supervision. They are a positive control for whether predictive training can induce useful geometry. A handwritten rule checking “to” versus “from” can solve this grammar. Success does not establish spontaneous language understanding.

## Data and channel

Reuse the 12 F260 names and eight objects. Train with one of those names and one of 12 different partners, Sara Billy Daisy Buddy Ollie Lila Jen Leo Jim Joe Bella Mark. Validate with partners Ellie Johnny Jill Emily. Before exclusions this gives 9,216 training and 3,072 validation rows. Reserve **all** pairings between F260 names for evaluation. Neither training inputs nor future targets may contain a report pair. Keep every source and derived target of a pair together across all objects. Check exact bytes, eight-ID segmentation including initial spaces and actual round trips. The proposed words occur in F257’s piece list. Verify full strings before fitting. Keep F260’s original 527 groups intact. Count any prior TinyStories overlaps for derived targets separately.

Cache each two-slot FP16 source payload. Fit identical 512→512→512 GELU maps to predict the two target slots by mean squared error, normalizing each output slot and rounding through FP16. No skip path. Seed 2651, same shuffled complete batches of 256, AdamW at 0.001, clip one, 2,000 updates, default PyTorch AdamW settings apart from the rate. Use both biases and standard PyTorch linear initialization. Scale the flattened input by 16 before projection. Use one epoch permutation after the next, repeating until the scheduled count. Check 0, 100, 500 and 2,000. Stop for nonfinite values or if the Order control cannot reach 80% same-order retrieval on validation by 500. Treat the latter as an inconclusive test of the predictor. Use terminal weights only. Frozen original geometry is the no-fit reference.

At read time compute each key from its own completed source payload alone. No observed future, candidate conditioning, teacher, role parser or surface text can enter ranking. Center each map on its own transformed F259 validation spans. Score concatenated cosine. Open the selected candidate’s **original** payload to recover its exact words. Also decode predicted keys separately against true future text, with exact and actor-position accuracy. Report a 1,024-byte key in addition to the 1,024-byte detail, or count recomputation. This tests selection, with no storage saving.

## Gates and decision

1. Prove a deterministic consequence oracle wins both orders and the Order oracle wins only same order using the actual frozen target payloads. Require ≥99% exact future decoding in each orientation on report clauses for the oracle and exact F260 control replication. Shuffle future buffers after writing and verify identical ranks. Exchange candidate keys while fixing details, then exchange details while fixing keys. Ranks must follow keys and emitted content must follow the selected payload.
2. Reuse `subword_events.score`, `audit260.independent` and F261 paired differences. Serialize and validate detail and key independently. For both orders require ≥60% half-credit with lower 95% bound above 50%, positive lower bound for nearer-minus-farther decoded events, and ≥10 points opposite-order advantage over Order with paired lower bound positive. Use 5,000 paired draws of whole name pairs, seed 260. Report ties, strict wins in both directions, effective rank, repeated keys and all four frames. A tie earns half only in balanced accuracy. With perfect detail the decoded advantage largely repeats the ranking result.
3. **Shortcut check.** A key identifying only the recipient can win every F260 choice. Also contrast the true match against a candidate with only the donor, recipient or object changed, same candidate template. Average over all eligible alternatives within each query. Drop a full query when a required alternative is absent and report coverage. A reversal success with any of these near chance supports a narrower claim. Require all three controls above 60% for a claim beyond the original reversal test. Test unfamiliar names or passive voice separately after this screen.

Do not regress to the mean of randomly ordered futures without a known style cue. That mean can erase actor direction again. If prediction succeeds, the next test is predicting a real subsequent span with the same frozen detail and a matched time-shuffled control.


## Implementation and decision

Use PCI card 0 (3090) with the F260 inference settings for all
frozen messages. Run the two fitted maps in FP32. Both maps see
the same shuffled minibatches. Each receives the signed, ordered
512 numbers of the same message and predicts the two normalized
FP16 slots of the next observation. Keep the F259 model unchanged.
Use the reranked original messages to measure event retrieval. Score
direct prediction against the target clause separately. Success
requires both role strata and the paired advantage for Consequence
as stated above. Count the additional three alternative tests as
diagnostics. They restrict interpretation of the primary result.

Check bitwise payload round trips, frozen states, zero and positive
updates and a small analytic control. Require identical greedy
decodes and key bytes from a fresh load, independent CPU recount
of directions, gains and decision, no nonfinite values, and
commands under 25 minutes. Block the comparison on a failed gate,
or report inconclusive if Order fails its learning check. Keep
the original report clauses out of calibration and fitting. The
result can only support a mechanism in a designed grammar.
