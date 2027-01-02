# F669 · Does matching paraphrases rescue name order?

**Verified partial result** · 2 January 2027 · **Source** `exp/00669` (code `b206bbe0`) · [Plan](../tasks/00657-event-geometry.md) · [Campaign](../../EVENT_SUMMARIES.md)

Does the same cosine head rank opposite-order descriptions above their role reversals more reliably after training on paraphrases?

Read the eight hash-verified F668 train and study files. Freeze every F263 message. Use independent dropout on both views in both conditions. Change only which wording is targeted. Keep this test separate from the event retention decision.

## Test

Compare raw cosine with a 512→256→64 projected cosine. Train the same LayerNorm, GELU and input dropout 0.1, seed 669, AdamW 0.001 on 128 distinct groups per batch with both transfer directions. In Copy match the same wording under new dropout. In Pair match the other name order from the same family. Use reciprocal in-batch cross entropy at temperature 0.07 with matched negatives and updates. Permit only one instance of each pair and object in the batch. Test after 500, 2,000 and 8,000 steps without selection.

For each row compare against the two directions of the opposite-order template, within family, on the supplied event with identical background. Require both directions and both query templates correct. Break no ties. Include a second test across families, from the same queries to a familiar template, stratified by whether the first name changes. Verify identity, role, first-mention and constant-vector controls in every depth. Measure unrelated cosine, key spread, effective rank and reversal margin. Check per-family and per-location rates, and bootstrap paired changes by actor pair.

Success for geometry requires at least 90% perfect within-family quartets on practiced grammar at eight, 75% on both new families at eight, and 70% per family at withheld 64 locations. Require a positive pair-bootstrap lower bound versus Copy on each length for a gain claim. A negative result only rules out advancing this search head alone. There is no global search here. Cap at 40 minutes.

## Results on the same roots

These are perfect four-case groups. Each of four queries has to prefer the paraphrase over its reversal. No match counts for a tie within 1e-8. The interval is the 2.5th to 97.5th percentile of the difference in percentage points over 2,000 paired resamples of 96 actor pairs. Shared names and repeated grammar limit its scope.

| Pieces | Groups | Raw | Copy | Pair | Pair gains / losses vs Copy | Difference interval |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 3,072 | 0 | 0 | 2,400 | 2,400 / 0 | 77.12 to 79.30 |
| 16 | 6,144 | 0 | 0 | 4,757 | 4,757 / 0 | 76.06 to 78.74 |
| 32 | 12,288 | 0 | 0 | 6,479 | 6,479 / 0 | 50.77 to 54.62 |
| 64 | 24,576 | 0 | 4 | 92 | 92 / 4 | 0.21 to 0.52 |

| Pair by family | 8 | 16 | 32 practiced | 32 new | 64 practiced | 64 new |
|---|---:|---:|---:|---:|---:|---:|
| gave / got | 768/768 | 1,520/1,536 | 2,198/2,304 | 0/768 | 0/4,608 | 0/1,536 |
| handed / received | 768/768 | 1,520/1,536 | 2,193/2,304 | 0/768 | 2/4,608 | 0/1,536 |
| sent / took | 768/768 | 1,480/1,536 | 1,877/2,304 | 0/768 | 0/4,608 | 0/1,536 |
| double object / passive | 96/768 | 237/1,536 | 211/2,304 | 0/768 | 90/4,608 | 0/1,536 |

**Changing how the same event is described helped.** At eight, raw cosine got 11,923/12,288 individual cross-family queries right at matching name order and 379 when it changed. Pair reached 10,466 and 10,504. At 64 the corresponding Pair scores were 64,153 and 35,858 out of 98,304. The keys still varied. Their effective rank within depth ranged from 23.3 to 29.7 of 64 and mean cosine against the same object, placement and template from a different actor pair ranged from 0.19 to 0.38. Random stories may produce different similarities.

**The geometry gate failed.** Short new verbs transferred. The changed construction, every withheld position and the longest familiar passages remained unreliable, even though the lower bound on improvement was positive at each depth. At 500, 2,000 and 8,000 steps, Pair solved 73.50%, 79.62% and 78.125% of quartets at eight, versus 0.54%, 0.50% and 0.37% at 64. Keep the leaf observation. Try training the writer for the event instead of continuing to fit one projection on top of reconstruction vectors. Nothing here demonstrates a loss of information or solves archive search.

## Checks and reproduction

All eight F668 files matched their hashes. The role control passed all 46,080 groups, first mention passed none, and constant keys tied. The input and target projections shared weights. Random batches and initial parameters were matched and each batch had both directions of 128 distinct pair and object combinations. Pair used supervised equivalence, with the same negatives by event identity in both arms. A reversed event had exactly the same surrounding material. Other negatives could have other backgrounds. Reloading both checkpoints reproduced the keys. A separate CPU implementation grouped by actors and compared 16-by-16 matrices to verify all choices and subgroups. Both CUDA test suites passed.

Use `make all OUT=/fresh/geometry` with archived F668 roots or supply `ROOTS=...`. The run used a verified local mirror, `make check`, lab admission under `events669`, then `make fit audit`. [Files](/home/user/data/research/llm-fundamentals/exp_00669/001_geometry/) include both checkpoints, keys, subgroup counts, bootstrap and spread, audit, hashes and logs.
