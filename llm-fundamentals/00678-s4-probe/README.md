# F678 · Can a frozen middle summary carry a transfer?

**Verified** · 2 January 2027 · **Source** `exp/00678` (code `8f322f4c`) · [Plan](../tasks/00666-s4-probe.md) · [Campaign](../../S4_EXPANSION.md)

Can a fixed reader recover a transfer from the original S2 and detect a switched middle before testing S4?

Use F321 Random and the F257 tokenizer on the RTX 3090. Freeze the writer and reader. S1, S2 and S3 span IDs 0–7, 4–11 and 8–15. Serialize each pair of vectors as 1,024 bytes. Only the role probe learns.

## Open controls

Use the F668 transfer generator with seed 678. Surround each eight-ID clause with four neutral IDs per side from separate filler clauses. Cross mention order and transfer direction in quartets with fixed filler. Separate 320 train, 96 study and 80 reserved unordered name pairs. Use eight objects. Fit the first two families (20,480 rows). Study those families and separately two unfamiliar ones (12,288 total). Keep reserved examples unused.

Check the source hashes, panel identities, original leaf round trip and deliberately reversed role messages. Stop on missing groups, broken controls or less than 98% original ID recovery per leaf. Fit a factored probe on true S2 only. Use a hidden width of 512 and supervise first name, second name, object and transfer direction. Seed 678, AdamW at 0.001 with decay 0.01, batch 256 and 3,000 updates. Inspect at 500 and use the final weights. Require at least 95% complete transfers and 90% complete quartets on familiar study wording and at most 5% correct after reversing the transfer. If it fails, diagnose the reader before drawing conclusions about subsequent expansions.

Compare true S2 to splicing the inner slots of S1 and S3 and to rewriting S2 from their decoded IDs. Also use the F321 native binary parent on S1 and S3 alone, transmit the root, expand both endpoints and repeat both controls. Record ID, exact-window and role recovery separately. The probe is supervised, with a controlled grammar and fixed clause location. No parent training here. Cap at 25 minutes.

## Result

**The original S2 passed.** All 6,144 familiar transfers were correct, including all four wordings and directions for each of 1,536 groups. Reversing the transfer while keeping the first person mentioned fixed made every answer wrong relative to the old labels. Changing mention order alone preserved every answer. The decoder reproduced every ID from all three original leaves across 12,288 study examples.

| Message supplied to the same readout | Exact roles | All four | Correct IDs | Exact eight IDs | Mean cosine |
|---|---:|---:|---:|---:|---:|
| Original S2 | 100.00% | 100.00% | 100.00% | 100.00% | 1.0000 |
| Reverse the transfer | 0.00% | 0.00% | 75.00% | 0.00% | 0.9144 |
| Change mention order | 100.00% | 100.00% | 50.00% | 0.00% | 0.8859 |
| Join inner slots | 55.58% | 31.32% | 20.58% | 0.00% | 0.8133 |
| Decode endpoints and rewrite | 100.00% | 100.00% | 100.00% | 100.00% | 1.0000 |
| Binary root, then join | 52.47% | 25.20% | 21.31% | 0.00% | 0.8047 |
| Binary root, then rewrite | 100.00% | 100.00% | 100.00% | 100.00% | 1.0000 |

All percentages use familiar wording and the original reference, including after an intervention. Cosine averages corresponding vectors over all 12,288 cases. The reversed transfer is **closer** than the valid paraphrase by this metric. Joining the left leaf's second vector to the right leaf's first vector lost 44.42 percentage points of role accuracy (95% paired interval −51.60 to −37.40 across 96 actor pairs, 5,000 resamples, seed 678). Each vector comes from a different position in a causal reader. The division into two vectors does not give us two freely exchangeable halves.

### A strong alternative

Freeze [F321 Random](../00321-subword-repeat/README.md). Feed just the two outer summaries to its existing binary merge, save the 1,024-byte result and reconstruct both endpoints. This recovered all 16 IDs in all 12,288 cases. Taking IDs 4 through 11 from that output and running the frozen leaf writer again restored all familiar transfers. This uses extra text decoding and encoding. It gives a reference for a direct expansion into three summaries that could avoid that work. The parent never saw S2 in this control.

### Limits

The original probe got 3,024/3,072 (98.44%) with sent/took, but only 6/3,072 (0.20%) on the shifted double-object and passive constructions. The original text was always correct. Restrict preservation claims to qualified wording. No general semantic or retrieval claim follows. The transfer location was fixed. The original probe needed supervision. Its first checkpoint also got all familiar transfers right.

### Reproduce

Use the [study](../dev/expansion/probe.py), [reader](../dev/expansion/role.py), [tests](../dev/expansion/test_role.py) and [independent recount](../dev/expansion/check_probe.py). Run `make check`, then after lab admission run `make fit audit` here with a fresh `OUT`. The audit reloaded the saved reader, regenerated every prediction and verified counts with independently assembled groups. From the dev directory run `venv/bin/python -Bm unittest expansion.test_role`.

[Verified results](/home/user/data/research/llm-fundamentals/exp_00678/001_probe/verified.json) · [Raw predictions](/home/user/data/research/llm-fundamentals/exp_00678/001_probe/answers.npz) · [Hashes](/home/user/data/research/llm-fundamentals/exp_00678/001_probe/SHA256SUMS)
