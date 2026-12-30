# F260 · Do nearby summaries unpack the same event?

## Test

Use all three frozen F259 terminal checkpoints, each with its own greedy reader. Score the two ordered transmitted vectors at one complete eight-subword leaf. In hard-code arms look up only the selected pair. Keep all probe text out of fitting, selection and calibration. Center each slot with its mean from unrelated open validation examples, fixed before scores. Use the 2,048 fixed F259 validation spans.

For an unordered pair of names and one object, render the following four templates and their reversals. Every clause starts with a space and ends with a dot. The example uses Tom and Lily.

| Family | Sender first | Recipient first |
|---|---|---|
| A | Then Tom gave the ball to Lily. | Then Lily got the ball from Tom. |
| B | Then Tom handed the ball to Lily. | Then Lily received the ball from Tom. |

For each query choose between the same transfer and its reversal in each opposite-family template. Candidate token bags are identical. Half the comparisons preserve mention order and half reverse it. Report both separately. Score FP64 cosine with differences ≤1e−9 in absolute value and undefined comparisons counted as ties. Ties get 0 for strict accuracy and ½ for balanced accuracy. Also show raw cosine, paired role contrast, opposite-direction collisions, both-direction wins, and code Hamming ties where available. Role contrast compares the directions of vector changes on swapping names within each template. Taking this difference before normalization cancels fixed template offsets.

Decode without true prefixes or source states. Parse exact eight-ID frames with the panel vocabulary, distinct names, matched verb and preposition and exact punctuation. Compare sender, item and recipient with independently generated source labels. A different valid frame expressing the same transfer counts. Invalid frames fail all event metrics. Keep surface matches as diagnostics. Report source event recovery, strict nearer-source choice **and** correct unpacking, and the unconditional fraction of nearer decodes matching the query’s source event minus the fraction of farther decodes matching it. Ties contribute zero to this difference. Never use the query’s decoded guess as truth. A constant fluent answer earns no advantage. Show four fixed comparisons and labeled examples of each available outcome.

A positive result needs balanced accuracy ≥60% with a 95% lower bound above 50%, and a positive 95% lower bound on the nearer-minus-farther decoded advantage, in **each** mention-order stratum. Report the strict joint score separately to expose small absolute effects. Use 5,000 percentile resamples of unordered name pairs, seed 260, preserving objects, frames and directions and using identical draws across arms. Include leave-one-name-out ranges. Names recur across pairs. Intervals describe this vocabulary and four templates. Any one qualifying arm satisfies this screen. Report all three separately. Evidence would support transfer-role sensitivity on these templates. It cannot establish broad semantic emergence or a gain over the source encoder without further controls.

## Setup and gates

- F257 tokenization and byte-table checks yielded 64 pilot clauses from four disjoint pairs and two objects. The report uses all 66 pairs of 12 other names crossed with eight other objects. Scan F146 open train, validation and report for literal case-folded clauses. Remove an entire group on any hit. The train match “Then Max gave the ball to Lily.” removed one group. Validation and report had zero hits. This leaves 527 groups, 4,216 strings and 8,432 comparisons. Require at least 32 pairs, eight objects and 256 groups. Exact deduplication does not exclude paraphrases in training.
- CPU control checks require perfect true-token recovery and semantic-oracle retrieval, detection of reversals and repeated actors, ties for constant vectors and unordered lexical matches, and 100% versus 0% for aligned-token matching in the two strata. Unit tests also cover paraphrase credit, swapped decodes, invalid IDs, order bias, centering, scan boundaries and hash mismatch. These checks passed on the fixtures and corpus. No real-model measurements have been made here.
- **Caller prerequisite.** Save transmitted messages alone, clear caches, and verify identical free decodes after removing or changing hidden source handles. Substituted messages must decode identically to those same messages in isolation. Qualify all lengths and readouts separately. An isolation failure blocks that readout. Collapse by a learned arm is an outcome. If extending to 16/32/64 subwords, fix the event offset and matched filler in advance. Pass the eight generated IDs at that exact offset through the parser.

## Verification

Run in BF16 as in [F259](../00259-subword-slots/README.md). Pad a
partial batch to 256 with zero IDs. Validate each saved payload
by reloading the frozen weights, re-encoding, replaying only the
bytes and repeating the decision. Independently recount strict
event recovery and both order comparisons on CPU. Stop on a
control failure, any mismatch, nonfinite values or a command over
30 minutes. Use the 3090. No optimizer or exam.
