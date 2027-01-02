# F669 · Does matching paraphrases rescue name order?

**In progress** · [Plan](../tasks/00657-event-geometry.md) · [Campaign](../../EVENT_SUMMARIES.md)

Does the same cosine head rank opposite-order descriptions above their role reversals more reliably after training on paraphrases?

Read the eight hash-verified F668 train and study files. Freeze every F263 message. Use independent dropout on both views in both conditions. Change only which wording is targeted. Keep this test separate from the event retention decision.

## Test

Compare raw cosine with a 512→256→64 projected cosine. Train the same LayerNorm, GELU and input dropout 0.1, seed 669, AdamW 0.001 on 128 distinct groups per batch with both transfer directions. In Copy match the same wording under new dropout. In Pair match the other name order from the same family. Use reciprocal in-batch cross entropy at temperature 0.07 with matched negatives and updates. Permit only one instance of each pair and object in the batch. Test after 500, 2,000 and 8,000 steps without selection.

For each row compare against the two directions of the opposite-order template, within family, on the supplied event with identical background. Require both directions and both query templates correct. Break no ties. Include a second test across families, from the same queries to a familiar template, stratified by whether the first name changes. Verify identity, role, first-mention and constant-vector controls in every depth. Measure unrelated cosine, key spread, effective rank and reversal margin. Check per-family and per-location rates, and bootstrap paired changes by actor pair.

Success for geometry requires at least 90% perfect within-family quartets on practiced grammar at eight, 75% on both new families at eight, and 70% per family at withheld 64 locations. Require a positive pair-bootstrap lower bound versus Copy on each length for a gain claim. A negative result only rules out advancing this search head alone. There is no global search here. Cap at 40 minutes.
