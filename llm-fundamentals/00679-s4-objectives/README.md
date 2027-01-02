# F679 · Can S4 restore three usable summaries directly?

**Verified** · 2 January 2027 · **Source** `exp/00679` (code `e8693fd7`) · [Plan](../tasks/00667-s4-objectives.md) · [Campaign](../../S4_EXPANSION.md)

On the same training draws, what do ordered child reconstruction, shared-position agreement and masking before writing contribute?

Freeze F321 Random and the F678 role probe. Write three overlapping eight-ID children into one 1,024-byte FP16 parent. Expand that parent alone into all three children before decoding. No text path or original children at inference. Use the RTX 3090.

## Matched comparison

Train on F257 TinyStories training IDs only. Seed 679, draw 12,000 batches of 96 uniform 16-ID spans with replacement. No synthetic role training of the parent. Use identical starts and weights per arm. Initialize a residual encoder over all six child slots around the two outer summaries, apply the fixed F321 binary compression, then apply the fixed binary expansion with a learned residual over both endpoints predicting all six slots. Initialize its middle prediction as the inner slot join. Both residual networks have one hidden layer of width 1,024. Train them jointly with AdamW, peak 0.0003, 300 warmup steps, cosine decay to 0.00003, gradient clipping at 1 and weight decay 0.01. Inspect at 500, 3,000, 6,000 and 12,000 on a separate 512-example pilot. Use final weights. Stop an arm if nonfinite.

* R minimizes mean cosine distance to six frozen ordered slot targets.
* RC adds 0.05 times mean Jensen–Shannon divergence between the two decoded distributions for each shared position at temperature two.
* RP trains on half intact, one quarter missing the middle, one eighth each missing left or right. Remove the child before the parent writer. Targets stay intact for the loss.
* RCP adds the same agreement to RP. Compare each addition with and without the other.

Reopen one parent per case. Decode each reconstructed child independently and average softmax probabilities at shared positions at temperature one. Log wrong agreement, clashes, all three windows exact, each window, merged passage, per-child cosine and margin to another slot. Include original children and the F678 native binary join and rewrite controls. Test masking invariance with poisoned omitted inputs, damage an intact parent by exchanging records and verify the original reader again.

## Open evaluation

Use IDs 96–111 from the first 4,096 of F348's 8,192 open study stories in arrival order after the 512 pilot documents. One row per story. Flag exact matches of the entire passage and of the middle in F257 training. Hold the second 4,096 stories and F678 confirmation pairs for later. Cross-check with F678 study transfers. Familiar names in new pairs are primary. Interpret shifted grammar only as a probe limitation. Report paired differences by story and by unordered actor pair where relevant. These intervals condition on one fit.

Require at least 95% exact natural middle windows, ordered triples and merged passages, and familiar role accuracy within five percentage points of original. Check intact and missing-middle separately, including roles conditional on exact passages. The joint goal requires both settings. Count unobserved four-ID edge guesses separately and exclude them from the pass criterion. Score relative gains even if the candidate fails. A stronger diagnosis can follow a negative result. This experiment tests preservation, not storage savings, general semantics or search. Cap at 50 minutes.

## Result

**Reconstruction plus masking (RP) met the joint target.** With all inputs present or S2 hidden it recovered 4,095 of 4,096 complete ordered triples and merged passages and every middle window. On the separate transfer panel, the role reader got 100% on intact inputs and 97.71% with the middle hidden. The biggest limitation was concentrated in one name.

**Agreement alone did not make the representation robust to omissions.** With S2 absent, adding C to R lost 408 complete triples and increased shared wrong IDs from 28 to 195. Adding C to RP left the missing-middle score unchanged, cost about 3.4 times as much training time and produced no clear role gain. Both masked arms met the aggregate criteria. Carry RP forward as the simpler direct candidate.

**Rewriting through text remains a strong reference.** The native binary root never observes S2. After decoding and rewriting the middle it recovered every window in all 4,096 stories and all 6,144 familiar transfers. Direct expansion avoids decoding text to produce the three messages. We have not established faster deployment. Each learned parent has the same byte budget as the binary reference. Its 1,024 bytes exceed the 32 bytes needed to store the 16 raw IDs.
## What the three objectives changed

[Inspect examples and compare all runs](/home/user/data/research/llm-fundamentals/exp_00679/001_objectives/explorer.html)

All four models trained on the same 1,152,000 sampled TinyStories spans. Each has two trainable residual networks with 5,252,608 parameters in total. The frozen F321 binary writer and expander supply the initial two endpoints. The middle starts as their inner-slot join. A learned correction uses all three input messages before compression. Another correction predicts all three messages after expansion. Only a single 1,024-byte parent moves between the two stages. The three child losses use the original frozen messages. Neither role labels nor passage ID losses train these networks.

* **R** reconstructs each child.
* **C** adds agreement of the decoded probability distributions only at shared positions.
* **P** erases one input before the write on half the rows, with the middle twice as common as either edge.

### One story per row, 4,096 stories

Each S column requires eight exact subword IDs before merging. All three requires every one of the 24 predictions, including duplicate votes. Passage requires the 16 merged IDs. Disagreements and shared mistakes are counts out of 32,768 shared positions. Original transmits the children without a parent. Both binary controls transmit only one parent formed from the endpoints. Join uses their two inner slots. Rewrite decodes both endpoints and re-encodes the central eight IDs.

| Input | Method | S1 | S2 | S3 | All three | Passage | Disagreements | Same mistake |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Reference | Original children | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 0 | 0 |
| Reference | Binary join | 100.00% | 0.00% | 100.00% | 0.00% | 99.88% | 27,640 | 0 |
| Reference | Binary rewrite | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 0 | 0 |
| Intact | R | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 0 | 0 |
| Intact | RC | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 0 | 0 |
| Intact | RP | 100.00% | 100.00% | 99.98% | 99.98% | 99.98% | 0 | 0 |
| Intact | RCP | 100.00% | 100.00% | 99.95% | 99.95% | 99.95% | 0 | 0 |
| S2 missing | R | 99.05% | 95.70% | 97.90% | 93.53% | 96.70% | 183 | 28 |
| S2 missing | RC | 94.21% | 86.94% | 96.90% | 83.57% | 89.53% | 402 | 195 |
| S2 missing | RP | 100.00% | 100.00% | 99.98% | 99.98% | 99.98% | 0 | 0 |
| S2 missing | RCP | 100.00% | 100.00% | 99.98% | 99.98% | 99.98% | 0 | 0 |

### Transfer roles on the isolated middle message

Only the familiar grammar passed the primary F678 qualification. These 6,144 rows cover 96 unseen actor pairs, eight objects, two template families and four variations per family. Exact roles require both people in the correct roles and the right object. The last column counts correct triples among perfectly recovered 16-ID passages. The role reader never sees the decoded text.

| Input | Arm | Roles | All four variants | Middle text | Roles on exact passage |
|---|---|---:|---:|---:|---:|
| Intact | R | 100.00% | 100.00% | 100.00% | 6,144/6,144 |
| Intact | RC | 100.00% | 100.00% | 100.00% | 6,144/6,144 |
| Intact | RP | 100.00% | 100.00% | 100.00% | 6,144/6,144 |
| Intact | RCP | 100.00% | 100.00% | 100.00% | 6,144/6,144 |
| S2 missing | R | 97.82% | 94.47% | 81.07% | 5,727/5,856 |
| S2 missing | RC | 97.01% | 93.68% | 20.80% | 4,477/4,627 |
| S2 missing | RP | 97.71% | 94.53% | 100.00% | 6,003/6,144 |
| S2 missing | RCP | 97.49% | 94.14% | 100.00% | 5,990/6,144 |

### One outer child missing

The visible portion contains 12 observed IDs. The other four have no input copy. Count the latter as guesses. Read the percentage of exact 12-ID portions alongside the much easier fraction of correct individual observed IDs.

| Missing | Arm | Exact observed span | Observed IDs | Unobserved guesses | All 16 |
|---|---|---:|---:|---:|---:|
| S1 | R | 0.00% | 64.93% | 0.00% | 0 |
| S1 | RC | 0.00% | 64.98% | 0.01% | 0 |
| S1 | RP | 99.76% | 99.98% | 2.03% | 0 |
| S1 | RCP | 99.83% | 99.98% | 2.01% | 0 |
| S3 | R | 0.00% | 64.68% | 0.00% | 0 |
| S3 | RC | 0.00% | 64.62% | 0.01% | 0 |
| S3 | RP | 99.95% | 100.00% | 1.31% | 0 |
| S3 | RCP | 99.90% | 99.99% | 1.33% | 0 |

### What did the extra terms cost?

Elapsed GPU training loop seconds include pilot inspections. They exclude precomputing frozen targets, full evaluation and application startup. The cosine and closest-sibling margin average over 4,096 middle children with S2 absent. A positive margin favors the right child over both of its siblings.

| Arm | Seconds | S2 cosine | S2 margin | S2 closer to correct child |
|---|---:|---:|---:|---:|
| R | 46.7 | 0.9868 | 0.2001 | 4,096/4,096 |
| RC | 161.0 | 0.9863 | 0.1996 | 4,096/4,096 |
| RP | 47.1 | 0.9965 | 0.1927 | 4,096/4,096 |
| RCP | 161.3 | 0.9963 | 0.1923 | 4,096/4,096 |

### Matched differences with S2 missing

Changes in percentage points with 95% paired intervals from 5,000 resamples. Resample stories or actor pairs together across arms. These intervals omit variation across training seeds. Multiple contrasts are descriptive.

| Change | Exact ordered triples | Exact merged passage | Complete transfer |
|---|---:|---:|---:|
| RC minus R | -9.96 [-11.01, -8.89] | -7.18 [-8.03, -6.30] | -0.81 [-1.55, -0.21] |
| RCP minus RP | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | -0.21 [-0.52, +0.00] |
| RP minus R | +6.45 [+5.69, +7.23] | +3.27 [+2.73, +3.83] | -0.11 [-2.83, +2.43] |
| RCP minus RC | +16.41 [+15.28, +17.53] | +10.45 [+9.52, +11.38] | +0.49 [-2.69, +3.61] |

### A failure hidden by the mean

The following checks are exploratory. With S2 absent, RP made 141/6,144 transfer mistakes. **Every one involved Billy** (141 of 384 opportunities, 36.72%). RCP did the same on 154/384. Neither made a single error on any other name or object. The text of all three transfer windows was correct throughout this familiar panel. R made 134 errors, 131 involving Bob. Of those 134 errors, 116 survived a restriction to 4,826 rows with all three windows exactly right. These are failures of compatibility with a frozen reader. The decoded words remain an avenue for recovery. Test more readers before interpreting the identity effect.

Masking practice also made a large difference on the covered parts of passages with a missing outer child. It never recovered all 16 IDs in these tests. No observed window contains the four missing IDs. The guesses are not a test of redundant storage.

### Setup and limitations

The true leaves reproduced all three windows on every study story. On 512 cases, reloading a saved parent into a separate model gave identical expansions. Substituting invalid values for a hidden child before erasure never changed any parent bit. Swapping roots destroyed all exact endpoint passages. A first CUDA graph capture attempt failed on tuple indexing before any optimizer step. Stacking the same two endpoint tensors fixed capture. We repeated the qualification byte-for-byte before fitting.

None of the full evaluation passages appeared in the 1,152,000 parent training draws. The center eight IDs matched a sampled training center for 180 natural stories or any sampled child for 300. The transfer centers never matched. Across the **entire** underlying F257 training corpus, 80 of 4,096 full natural passages and 1,402 middles occurred. The earlier frozen codec has its own exposure history. One initialization, fixed message size, one overlapping parent level, short excerpts and a small supervised grammar limit generalization. This is an open reconstruction test. A correct window does not imply good natural-language retrieval.

### Reproduce

[Architecture](../dev/expansion/parent.py) · [Experiment](../dev/expansion/objectives.py) · [Training](../dev/expansion/train.py) · [Measurement](../dev/expansion/measure.py) · [Tests](../dev/expansion/test_objectives.py) · [Recount](../dev/expansion/check_windows.py)

Run `make check`, then after admission `make fit audit` here with a fresh output directory. The audit reopened every network, regenerated all 38 panels of predictions, checked averaging independently by summing probabilities at absolute positions, and checked the saved scores using a separate CPU implementation. For the supplemental artifacts run in `llm-fundamentals/dev` with the actual output path in `OUT` and the data root in `BASE`.

```sh
venv/bin/python -Bm unittest discover -s expansion -t .
venv/bin/python -Bm expansion.compare "$OUT"
venv/bin/python -Bm expansion.exposure "$BASE" "$OUT"
venv/bin/python -Bm expansion.view "$BASE" "$OUT" "$OUT/explorer.html"
```

[Verified counts](/home/user/data/research/llm-fundamentals/exp_00679/001_objectives/verified.json) · [Bootstrap](/home/user/data/research/llm-fundamentals/exp_00679/001_objectives/paired.json) · [Exposure and conditional errors](/home/user/data/research/llm-fundamentals/exp_00679/001_objectives/exposure.json) · [Hashes](/home/user/data/research/llm-fundamentals/exp_00679/001_objectives/SHA256SUMS)
