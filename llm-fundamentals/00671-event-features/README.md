# F671 · Do pretrained word features transfer the roles?

**Verified partial result** · 2 January 2027 · **Source** `exp/00671` (code `745ef989`) · [Plan](../tasks/00659-event-features.md) · [Campaign](../../EVENT_SUMMARIES.md)

Can prior language features rescue shifted phrasing without any supervised examples of that construction?

Reuse the F670 writer, real F668 panel, seed, schedule, two FP16 slots and score gates. Replace the embedding table by a trained linear projection of frozen language states with per-token layer normalization. Run a lexical lookup and a contextual version of each source. The F258 reader is local and causal, the F612 E5-base-v2 encoder is bidirectional. Interpret comparisons within a source. The larger model has different data, size, vocabulary and layer depth.

## Test

For F258 use terminal.pt with digest 9b493b9a5d4ff9907e4a6a0fc0be1887efe522e7ca8baf46b92fce653b384b9b. For E5 use the six pinned F612 files at revision f52bf8ec8c7124536f0efb74aca902b2995e5bcd. Use each word table or final hidden states in that model’s usual passage format. Use only the states at the eight original pieces, before pooling. Require distinct WordPiece identities and verify exact tokenization. Cache repeated 8-piece leaves by literal input, never by answer, split label or location. Frozen features are computed per clause only. The writer only sees the projected vectors. Check a fresh encoding against cached rows and confirm gradients and stored answers at every depth. Normalize each token independently. No statistics from other examples.

Run all four fits with the F670 schedule of 8,000 updates, including the 500 and 2,000 readings. Use the same sampled IDs and initialize the shared writer identically. Score exact triples, four-row groups, reversal and permutation controls, raw similarity and per-template behavior. Report gains and losses on the same identities between word and contextual versions at 64, with a paired interval by unordered actors. Require all [event gates](../../EVENT_SUMMARIES.md) before claiming success. If several pass, rank by the lowest held-position group score at 64, then smaller frozen model. Keep confirmation actors sealed. If only shifted syntax fails again, test a reader that copies token identity separately from assigning roles. Cap this study at 70 minutes.

## What transferred?

Every exact answer needs all three fields. The eight-piece columns measure a single clause. The last three columns require perfect groups of four on the two withheld positions in 64-piece passages. The familiar column combines the first two template families.

| Input | Checks /18 | Familiar /6,144 | New verbs /3,072 | Shifted syntax /3,072 | Familiar groups /3,072 | Verb groups /1,536 | Shifted groups /1,536 |
|---|---:|---:|---:|---:|---:|---:|---:|
| F670 scratch | 10 | 5,964 | 2,283 | 200 | 2,830 | 486 | 0 |
| TinyStories words | 10 | 6,045 | 858 | 313 | 2,822 | 0 | 0 |
| TinyStories contextual | 10 | 6,122 | 1,425 | 524 | 2,996 | 31 | 0 |
| E5 words | 0 | 289 | 67 | 131 | 0 | 0 | 0 |
| E5 contextual | 10 | 5,717 | 1,896 | 2,717 | 2,336 | 127 | 915 |

Across all 98,304 long cases, changing from word lookup to the final contextual states from the same model gave these paired changes. The last column uses 2,000 resamples of 96 actor pairs.

| Model | Gained | Lost | Net change, percentage points | 95% interval |
|---|---:|---:|---:|---:|
| TinyStories | 12,134 | 4,750 | +7.51 | 5.03 to 10.02 |
| E5 | 75,735 | 501 | +76.53 | 72.97 to 79.84 |

**The best transfer depends on the wording.** TinyStories contextual states recovered 6,122/6,144 short familiar triples, yet only 524/3,072 shifted ones. E5 contextual states raised the latter to 2,717/3,072, above 80%. They missed the familiar threshold and the new-verb threshold. The 64-piece shifted group fraction at the new locations was 915/1,536, just below 60%. None passed every gate. In the E5 word-only fit the model repeated a single person in both slots in 11,259 of the 12,288 shortest passages. That failure cannot serve as evidence for a limit of E5 in general.

**Which verb failed?** With E5 contextual inputs, “sent” solved 1,418/1,536 at eight pieces. “Took” solved 478/1,536. In all 1,536 “took” cases the object was correct. A direct recount on template 5 of the saved eight-piece predictions found 450 reversed name pairs and 209 answers repeating one name. The task defines giver as the source of the transfer, including a transfer that the recipient initiates. Redirect the next test to role selection and word identity.

**Matching and recovery disagree in both directions.** An additional cross-tab after training showed exactly which quartets passed only one test. On contextual E5 at 64, 13,466 passed both, 6,428 passed cosine only, 42 passed role recovery only and 4,640 passed neither. The two slots averaged 0.988 cosine to one another, so role recovery does not demonstrate two independent channels. This test compares matched alternatives within a family. It does not measure archive retrieval.

## Controls and interpretation

Both checkpoints are frozen. The F258 reader came from this repository’s TinyStories training. E5 uses the same files as F612. Changing to a contextual vector also changes positional information and computation inside the frozen model. The paired fits test the utility of the whole interface. Their scale and pretraining corpora differ. The shifted constructions were withheld from the supervised fit, and they might occur in pretraining.

All eight source files matched F668. Each preflight covered 3,840 passages in 933 distinct leaves. For every literal eight-piece sequence, a sorted exact key returned the frozen states, with no role, location or pair metadata in the network input. The actual fit used 33,792 distinct leaves including test inputs. Each feature came from that leaf alone. No training statistics were fitted on combined data. E5 preserved every piece boundary with a one-to-one correspondence over this vocabulary. The loader verified its fixed position IDs independently. Only original token positions supplied features. The two summary vectors at each edge cost 256 bytes as in F670.

Both fits within a source start from the same projection and writer weights. All use F670’s seed and draw calls. Batch identity follows from the random generators and code, without a separate row trace. Excluding frozen features, the local writer has 93,576 trainable parameters and the E5 writer 126,344. The original 10,000-entry table is replaced. Each pass recomputed frozen features, checked cache hashes, reloaded the learned parameters, regenerated the exact stored messages, recomputed decisions and independently verified role scores and cosine groups. The scorer’s known, flipped and first-mention controls scored 100%, 0% and 50%. Both CUDA test suites passed.

## Reproduction

Use `make all OUT=/fresh/features` with the F668 archive, F257, F258 and F612 on the RTX 3090. The original run used local mirrors through `ROOTS`, `INPUT` and `E5`. Run `make check` before `make fit audit`. The ledger is `events671`. [Run files](/home/user/data/research/llm-fundamentals/exp_00671/001_features/) contain hashes, four writer checkpoints, FP16 messages, predictions, diagnostics and verification. The frozen features are reproducibly regenerated. [Inspect the same examples](/home/user/data/research/llm-fundamentals/2027-01-02-events/index.html) across readers.

To rebuild the optional browser from archived outputs, run `make gallery PAGE=/fresh/index.html`. The same examples apply to all seven paths and both tables use the same reader filters.

## Full results

### TinyStories words

<details><summary>Full counts, template scores and controls</summary>

The final checkpoint passed 10 of 18 fixed checks. Complete triples and four-case groups below come from the stored root with a learned readout. The last column uses raw cosine to choose the equivalent description over its reversal, requiring all four directions and wordings to agree.

| Pieces | Study rows | 500 steps | 2,000 steps | 8,000 steps | Perfect groups | Shuffled / flipped exact | Cosine groups |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 12,288 | 9.38% | 10.59% | 7,216 | 1,489/3,072 | 2 / 494 | 1,544 |
| 16 | 24,576 | 7.30% | 9.49% | 14,072 | 2,926/6,144 | 10 / 917 | 3,088 |
| 32 | 49,152 | 5.30% | 8.76% | 27,674 | 5,749/12,288 | 21 / 1,715 | 6,164 |
| 64 | 98,304 | 2.93% | 7.76% | 54,381 | 11,278/24,576 | 37 / 3,154 | 12,314 |

| Wording | 8 exact | 32 new exact | 64 practiced exact | 64 new exact | 64 new groups |
|---|---:|---:|---:|---:|---:|
| gave / got | 3,023/3,072 | 2,971/3,072 | 17,680/18,432 | 5,895/6,144 | 1,412/1,536 |
| handed / received | 3,022/3,072 | 2,969/3,072 | 17,655/18,432 | 5,890/6,144 | 1,410/1,536 |
| sent / took | 858/3,072 | 718/3,072 | 4,113/18,432 | 1,368/6,144 | 0/1,536 |
| double object / passive | 313/3,072 | 260/3,072 | 1,343/18,432 | 437/6,144 | 0/1,536 |

At 64, the centered effective rank was 18.76 of 128. The two slots had mean cosine 0.452. In the full test 0 reversal pairs had identical bytes. These measures alone cannot establish semantic equivalence.

Exact cases by template, in table order from the first verb through the passive form, with one eighth of the rows per template.

* 8 pieces · 1,512 · 1,511 · 1,510 · 1,512 · 196 · 662 · 116 · 197
* 16 pieces · 2,987 · 3,000 · 2,984 · 3,002 · 356 · 1,188 · 256 · 299
* 32 pieces · 5,938 · 5,946 · 5,932 · 5,949 · 603 · 2,268 · 491 · 547
* 64 pieces · 11,798 · 11,777 · 11,782 · 11,763 · 1,125 · 4,356 · 874 · 906

</details>

### TinyStories contextual

<details><summary>Full counts, template scores and controls</summary>

The final checkpoint passed 10 of 18 fixed checks. Complete triples and four-case groups below come from the stored root with a learned readout. The last column uses raw cosine to choose the equivalent description over its reversal, requiring all four directions and wordings to agree.

| Pieces | Study rows | 500 steps | 2,000 steps | 8,000 steps | Perfect groups | Shuffled / flipped exact | Cosine groups |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 12,288 | 23.72% | 64.73% | 8,071 | 1,562/3,072 | 9 / 14 | 2,498 |
| 16 | 24,576 | 18.71% | 64.10% | 15,931 | 3,098/6,144 | 12 / 41 | 4,914 |
| 32 | 49,152 | 15.00% | 63.38% | 31,448 | 6,158/12,288 | 23 / 59 | 9,579 |
| 64 | 98,304 | 11.08% | 62.17% | 61,765 | 12,102/24,576 | 34 / 161 | 18,661 |

| Wording | 8 exact | 32 new exact | 64 practiced exact | 64 new exact | 64 new groups |
|---|---:|---:|---:|---:|---:|
| gave / got | 3,059/3,072 | 3,057/3,072 | 18,286/18,432 | 6,096/6,144 | 1,500/1,536 |
| handed / received | 3,063/3,072 | 3,063/3,072 | 18,285/18,432 | 6,098/6,144 | 1,496/1,536 |
| sent / took | 1,425/3,072 | 1,338/3,072 | 7,600/18,432 | 2,531/6,144 | 31/1,536 |
| double object / passive | 524/3,072 | 406/3,072 | 2,146/18,432 | 723/6,144 | 0/1,536 |

At 64, the centered effective rank was 25.80 of 128. The two slots had mean cosine 0.519. In the full test 0 reversal pairs had identical bytes. These measures alone cannot establish semantic equivalence.

Exact cases by template, in table order from the first verb through the passive form, with one eighth of the rows per template.

* 8 pieces · 1,529 · 1,530 · 1,529 · 1,534 · 465 · 960 · 214 · 310
* 16 pieces · 3,060 · 3,064 · 3,057 · 3,070 · 881 · 1,893 · 427 · 479
* 32 pieces · 6,114 · 6,113 · 6,109 · 6,140 · 1,645 · 3,700 · 838 · 789
* 64 pieces · 12,202 · 12,180 · 12,176 · 12,207 · 3,150 · 6,981 · 1,604 · 1,265

</details>

### E5 words

<details><summary>Full counts, template scores and controls</summary>

The final checkpoint passed 0 of 18 fixed checks. Complete triples and four-case groups below come from the stored root with a learned readout. The last column uses raw cosine to choose the equivalent description over its reversal, requiring all four directions and wordings to agree.

| Pieces | Study rows | 500 steps | 2,000 steps | 8,000 steps | Perfect groups | Shuffled / flipped exact | Cosine groups |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 12,288 | 12.82% | 10.68% | 487 | 0/3,072 | 0 / 509 | 0 |
| 16 | 24,576 | 8.10% | 10.34% | 876 | 0/6,144 | 1 / 864 | 0 |
| 32 | 49,152 | 6.52% | 10.97% | 1,587 | 0/12,288 | 1 / 1,644 | 0 |
| 64 | 98,304 | 4.85% | 10.23% | 3,531 | 0/24,576 | 9 / 3,450 | 0 |

| Wording | 8 exact | 32 new exact | 64 practiced exact | 64 new exact | 64 new groups |
|---|---:|---:|---:|---:|---:|
| gave / got | 145/3,072 | 109/3,072 | 704/18,432 | 227/6,144 | 0/1,536 |
| handed / received | 144/3,072 | 109/3,072 | 710/18,432 | 230/6,144 | 0/1,536 |
| sent / took | 67/3,072 | 74/3,072 | 548/18,432 | 192/6,144 | 0/1,536 |
| double object / passive | 131/3,072 | 106/3,072 | 690/18,432 | 230/6,144 | 0/1,536 |

At 64, the centered effective rank was 22.54 of 128. The two slots had mean cosine 0.517. In the full test 0 reversal pairs had identical bytes. These measures alone cannot establish semantic equivalence.

Exact cases by template, in table order from the first verb through the passive form, with one eighth of the rows per template.

* 8 pieces · 70 · 75 · 69 · 75 · 13 · 54 · 68 · 63
* 16 pieces · 110 · 122 · 111 · 122 · 31 · 96 · 100 · 184
* 32 pieces · 228 · 209 · 228 · 208 · 70 · 219 · 198 · 227
* 64 pieces · 469 · 462 · 479 · 461 · 173 · 567 · 434 · 486

</details>

### E5 contextual

<details><summary>Full counts, template scores and controls</summary>

The final checkpoint passed 10 of 18 fixed checks. Complete triples and four-case groups below come from the stored root with a learned readout. The last column uses raw cosine to choose the equivalent description over its reversal, requiring all four directions and wordings to agree.

| Pieces | Study rows | 500 steps | 2,000 steps | 8,000 steps | Perfect groups | Shuffled / flipped exact | Cosine groups |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 12,288 | 8.37% | 73.33% | 10,330 | 1,885/3,072 | 4 / 469 | 2,488 |
| 16 | 24,576 | 7.43% | 69.50% | 20,042 | 3,545/6,144 | 13 / 924 | 4,978 |
| 32 | 49,152 | 5.47% | 67.30% | 39,708 | 6,931/12,288 | 29 / 1,850 | 9,977 |
| 64 | 98,304 | 3.83% | 63.28% | 78,765 | 13,508/24,576 | 53 / 3,714 | 19,894 |

| Wording | 8 exact | 32 new exact | 64 practiced exact | 64 new exact | 64 new groups |
|---|---:|---:|---:|---:|---:|
| gave / got | 2,861/3,072 | 2,766/3,072 | 16,487/18,432 | 5,497/6,144 | 1,179/1,536 |
| handed / received | 2,856/3,072 | 2,756/3,072 | 16,409/18,432 | 5,473/6,144 | 1,157/1,536 |
| sent / took | 1,896/3,072 | 1,843/3,072 | 10,963/18,432 | 3,659/6,144 | 127/1,536 |
| double object / passive | 2,717/3,072 | 2,567/3,072 | 15,212/18,432 | 5,065/6,144 | 915/1,536 |

At 64, the centered effective rank was 18.54 of 128. The two slots had mean cosine 0.988. In the full test 0 reversal pairs had identical bytes. These measures alone cannot establish semantic equivalence.

Exact cases by template, in table order from the first verb through the passive form, with one eighth of the rows per template.

* 8 pieces · 1,418 · 1,443 · 1,418 · 1,438 · 1,418 · 478 · 1,392 · 1,325
* 16 pieces · 2,786 · 2,804 · 2,743 · 2,805 · 2,738 · 963 · 2,690 · 2,513
* 32 pieces · 5,499 · 5,547 · 5,453 · 5,558 · 5,468 · 1,896 · 5,299 · 4,988
* 64 pieces · 10,913 · 11,071 · 10,829 · 11,053 · 10,813 · 3,809 · 10,496 · 9,781

</details>
