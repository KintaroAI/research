# F668 · Who gave what to whom in a stored passage?

**Verified negative** · 2 January 2027 · **Source** `exp/00668` (code `ddb9f683`) · [Plan](../tasks/00656-event-roles.md) · [Campaign](../../EVENT_SUMMARIES.md)

Can one supervised readout recover the whole transfer from the supplied frozen root across wording, people and placement?

Use the F257 subword vocabulary and F263 Mean (SHA-256 c8920645e429ab80c90d7e203ab6d5ee639a25b2400b9d371161d3a461f40c52) on an RTX 3090. Serialize two FP16 vectors of width 256 per node. The direct readout receives only the root, without depth, text, child, cast or position. The frozen decoder with depth is a separate diagnostic.

## Preregistered panel and decision

Use 32 names, eight objects and F271’s eight templates. Order unordered pairs by cyclic distance within the name list. Train on distances 1–10, evaluate 11–13 and reserve 14–16 for confirmation. Split before rendering. For each pair, object and family cross the two directions with both mention orders. Keep filler identical across all four, include distracting names and objects and allow only one transfer. Train on the first two families. Reserve sent/took and double-object/passive. Use one eight-piece clause at every depth. Train on all aligned positions except index 1 at 32 and indices 2 and 5 at 64, zero-based. Evaluate all 15 positions across 8, 16, 32 and 64. Reserve within-leaf offsets and multiple transfers for later.

Preflight the vocabulary, strict text parser and splits. Exercise the exact scorer with lossless role vectors and permuted messages, and with first-name guesses. Test the actual writer path at each depth, including new positions. Stop for broken transmission, missing groups or label errors. Imperfect decoded text is a result.

Cache roots once. Fit a shared two-hidden-layer MLP with three categorical outputs by summed cross entropy. Use seed 668, batch 256, AdamW at 0.001, 8,000 updates with 500 and 2,000 inspections. No checkpoint selection. First check the same fit can recover at least 99% from known role vectors in 500 steps. Report shuffled root and reversed controls, answer identity and errors by field, whole triples, four-row joint recovery and a pair bootstrap. Separately decode the saved root with the supplied depth and apply a stipulated grammar rule. Check token recovery and input integrity independently. This test does not measure routing, spontaneous meaning or open vocabulary.

Use the [campaign criteria](../../EVENT_SUMMARIES.md). If the direct reader fails but the grammar control succeeds, test a different access path. Never treat a reader failure alone as erasure. Cap this study at 65 minutes including setup.

## What happened

The direct reader failed 17 of 18 checks. All counts below require one correct triple on a new actor pair. A quartet requires all four combinations of direction and name order correct. The grammar diagnostic has rules for all eight templates and uses the depth to regenerate the text. The literal column gives it the true locations of the three fields, even if the other words were damaged.

| Pieces | Direct | Perfect quartets | Strict grammar | All three literal tokens | Shuffled | Reversed |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 7,384/12,288 | 1,386/3,072 | 12,288 | 12,288 | 2 | 25 |
| 16 | 13,117/24,576 | 2,378/6,144 | 24,572 | 24,576 | 9 | 118 |
| 32 | 17,894/49,152 | 3,214/12,288 | 48,088 | 48,425 | 13 | 127 |
| 64 | 33,180/98,304 | 4,502/24,576 | 58,056 | 68,868 | 29 | 172 |

| Family | Direct 8 | Direct 64 practiced | Direct 64 withheld | Grammar 64 withheld |
|---|---:|---:|---:|---:|
| gave / got | 2,877/3,072 | 13,504/18,432 | 1/6,144 | 3,612/6,144 |
| handed / received | 2,870/3,072 | 13,605/18,432 | 1/6,144 | 3,061/6,144 |
| sent / took | 1,635/3,072 | 6,056/18,432 | 1/6,144 | 3,986/6,144 |
| double object / passive | 2/3,072 | 11/18,432 | 1/6,144 | 3,538/6,144 |

At 32, a new position reduced direct recovery to 6/12,288. The same roots yielded 12,043/12,288 through the decoder. At 64, the decoder recovered 6,017,028/6,291,456 individual tokens, but only 83,140 givers and 83,919 recipients compared with 95,134 objects. Correct text in the three slots is an optimistic diagnostic for that decoding path. Another decoder could do better. No opposite transfers produced identical root bytes.

The 563,272-parameter reader reached 6.29%, 50.65% and 60.09% at eight and 0.25%, 0.93% and 33.75% at 64 at the three scheduled readings. The 500-update control using known role vectors solved every test case. The first-name rule solved 512/1,024 preflight rows and the flipped control zero. A second parser and scorer rebuilt all 430,080 rows, verified the split and filler controls, recounted every cell and checked the 2,000-draw intervals grouped by pair. Reloading the checkpoint reproduced every direct prediction. Both CUDA test runs passed.

## Interpretation and reproduction

Training on 245,760 aligned passages did not teach the shallow reader a position-independent operation. Even exact wording reconstruction at eight coexisted with 2/3,072 on the shifted grammar. Measure geometry on these same bytes, then try a recursive writer optimized for roles. This compares one direct fit with a privileged diagnostic. It cannot bound the information accessible to every learned reader. The 1,024-byte root is larger than the input IDs. There is no storage saving here.

Run `make all OUT=/fresh/roles` here after F257 and F263, with the topic environment. The original run used hash-checked local copies of the three listed inputs, `make check`, lab admission under `events668`, then `make cache fit audit`. GPU inputs used BF16 autocast with FP16 transmission. The reader used FP32 with TF32 allowed. [Outputs](/home/user/data/research/llm-fundamentals/exp_00668/001_roles/) include setup, frozen roots, decoded text IDs, checkpoint, per-row answers, metrics, independent audit, hashes and logs. The held confirmation pairs were excluded.
