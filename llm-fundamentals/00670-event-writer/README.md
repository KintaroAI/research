# F670 · Can the writer learn to keep one event?

**Verified partial result** · 2 January 2027 · **Source** `exp/00670` (code `f084b8fe`) · [Plan](../tasks/00658-event-writer.md) · [Campaign](../../EVENT_SUMMARIES.md)

Can a shared, two-slot recursive Transformer trained for complete event recovery handle new people combinations, grammar and positions?

Use the exact F668 token sequences and labels. Replace reconstruction with a learned event-specific writer. Use no pretrained language features. Each call sees eight embeddings or the four ordered summary vectors of its two children. Pass two width-64 FP16 vectors up each edge. No skip path across the bottleneck.

## One supervised candidate

Use a shared two-layer bidirectional Transformer with learned summary queries, input positions, and separate leaf and parent indicators. Use a linear three-field readout on the final message. No depth, identifiers, role hints or question at inference. Jointly train the writer and readout with the F668 role labels. Test known vectors, swapped labels and the first-mention shortcut. Confirm finite gradients and identical answers after storage at every depth. Stop on an invalid input, broken gradient or scoring control.

Sample a length uniformly per step then 128 rows from that length. Use AdamW at 0.001 for 8,000 steps with seed 670, warm up for 200 steps, then decay to 0.0001. Record 500 and 2,000 as development readings. Report the final checkpoint without selection. Use [the fixed event gates](../../EVENT_SUMMARIES.md), including all four permutations, and measure raw root similarity separately as in F669. Check all saved answers independently. Keep confirmation actors sealed. Report per-template, depth and position failures and vector collapse.

This tests a design as a whole. The writer, payload width, loss and readout change from F668. No single-factor attribution to one of these is warranted. If the new construction fails, try pretrained contextual word features before teaching that construction. Cap this study at 60 minutes.

## Results

The final checkpoint passed 10 of 18 fixed checks. Complete triples and four-case groups below come from the stored root with a learned readout. The last column uses raw cosine to choose the equivalent description over its reversal, requiring all four directions and wordings to agree.

| Pieces | Study rows | 500 steps | 2,000 steps | 8,000 steps | Perfect groups | Shuffled / flipped exact | Cosine groups |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 12,288 | 10.21% | 8.80% | 8,447 | 1,781/3,072 | 4 / 127 | 2,296 |
| 16 | 24,576 | 7.53% | 7.08% | 16,492 | 3,405/6,144 | 10 / 204 | 4,584 |
| 32 | 49,152 | 5.47% | 7.29% | 32,728 | 6,761/12,288 | 21 / 387 | 9,166 |
| 64 | 98,304 | 3.64% | 6.58% | 64,324 | 13,270/24,576 | 37 / 703 | 18,352 |

| Wording | 8 exact | 32 new exact | 64 practiced exact | 64 new exact | 64 new groups |
|---|---:|---:|---:|---:|---:|
| gave / got | 2,977/3,072 | 2,959/3,072 | 17,697/18,432 | 5,902/6,144 | 1,417/1,536 |
| handed / received | 2,987/3,072 | 2,964/3,072 | 17,709/18,432 | 5,905/6,144 | 1,413/1,536 |
| sent / took | 2,283/3,072 | 2,117/3,072 | 12,209/18,432 | 4,061/6,144 | 486/1,536 |
| double object / passive | 200/3,072 | 142/3,072 | 631/18,432 | 210/6,144 | 0/1,536 |

At 64, the centered effective rank was 23.04 of 128. The two slots had mean cosine 0.288. In the full test 0 reversal pairs had identical bytes. These measures alone cannot establish semantic equivalence.

Exact cases by template, in table order from the first verb through the passive form, with one eighth of the rows per template.

* 8 pieces · 1,490 · 1,487 · 1,497 · 1,490 · 926 · 1,357 · 80 · 120
* 16 pieces · 2,962 · 2,974 · 2,964 · 2,981 · 1,614 · 2,665 · 114 · 218
* 32 pieces · 5,912 · 5,935 · 5,916 · 5,955 · 3,214 · 5,229 · 214 · 353
* 64 pieces · 11,767 · 11,832 · 11,775 · 11,839 · 6,227 · 10,043 · 399 · 442

## Interpretation

**The learned writer solved the location problem on familiar grammar.** At withheld positions in the 64-piece passages it got 11,807/12,288 familiar triples right, versus 2/12,288 for F668 direct. All 10 familiar checks passed. Only 4,061/6,144 new-verb triples and 210/6,144 changed-construction triples were right there. No shifted-grammar quartet survived at those locations. These failures already appear at eight, before a single merge. At eight, the new verbs scored 2,283/3,072, the other constructions 200/3,072. The late improvement from 2,000 to 8,000 updates cautions against declaring this setup untrainable from early scores.

Five words, including “sent”, “took” and “given”, never appeared during these updates. “By” appeared in filler only. Transfer to new syntax is confounded with unfamiliar lexical cues. Try fixed lexical and contextual language inputs on identical splits. Keep this writer as a restricted event representation regardless of its eventual search performance.

## Controls and reproduction

The two slots use 256 bytes at every depth, a quarter of F668, still larger than 64 packed subword IDs. The Transformer has 717,128 parameters including a 640,000-parameter input table. Four heads per block, pre-normalization, GELU, gradient clipping at norm one and cosine learning-rate decay were used. Only the final message gets the three role losses. The event is supervised on every training row. Filler can repeat people and objects. A 32-name vocabulary and an aligned, unambiguous single event limit the inference. No free-form text, unseen people or retrieval claims.

Eight input hashes matched. The 4,096 known vectors, opposite vectors and first-name shortcut scored 100%, 0% and 50% respectively. These are scorer fixtures. Separate saved-root and gradient checks passed at all lengths. Reloaded weights regenerated identical test bytes and answers. A second implementation verified counts, bootstrap bounds and cosine decisions and a separate recount checked all template totals. Both CUDA test runs passed.

Use `make all OUT=/fresh/writer` with F668 roots and F257 vocabulary. The local run used `make check`, admission to `events670` and `make fit audit` with hash-checked mirrors. [Files](/home/user/data/research/llm-fundamentals/exp_00670/001_writer/) contain the network, training trace, FP16 messages, per-row outputs, subgroup scores, diagnostics, audit and hashes.
