# F678 · Can a frozen middle summary carry a transfer?

**In progress** · [Plan](../tasks/00666-s4-probe.md) · [Campaign](../../S4_EXPANSION.md)

Can a fixed reader recover a transfer from the original S2 and detect a switched middle before testing S4?

Use F321 Random and the F257 tokenizer on the RTX 3090. Freeze the writer and reader. S1, S2 and S3 span IDs 0–7, 4–11 and 8–15. Serialize each pair of vectors as 1,024 bytes. Only the role probe learns.

## Open controls

Use the F668 transfer generator with seed 678. Surround each eight-ID clause with four neutral IDs per side from separate filler clauses. Cross mention order and transfer direction in quartets with fixed filler. Separate 320 train, 96 study and 80 reserved unordered name pairs. Use eight objects. Fit the first two families (20,480 rows). Study those families and separately two unfamiliar ones (12,288 total). Keep reserved examples unused.

Check the source hashes, panel identities, original leaf round trip and deliberately reversed role messages. Stop on missing groups, broken controls or less than 98% original ID recovery per leaf. Fit a factored probe on true S2 only. Use a hidden width of 512 and supervise first name, second name, object and transfer direction. Seed 678, AdamW at 0.001 with decay 0.01, batch 256 and 3,000 updates. Inspect at 500 and use the final weights. Require at least 95% complete transfers and 90% complete quartets on familiar study wording and at most 5% correct after reversing the transfer. If it fails, diagnose the reader before drawing conclusions about subsequent expansions.

Compare true S2 to splicing the inner slots of S1 and S3 and to rewriting S2 from their decoded IDs. Also use the F321 native binary parent on S1 and S3 alone, transmit the root, expand both endpoints and repeat both controls. Record ID, exact-window and role recovery separately. The probe is supervised, with a controlled grammar and fixed clause location. No parent training here. Cap at 25 minutes.
