# F673 · Fuse two readers and keep the event together

**Verified on development pairs** · 2 January 2027 · **Source** `exp/00673` (code `4a2ce02a`) · [Plan](../tasks/00661-event-fusion.md) · [Campaign](../../EVENT_SUMMARIES.md)

Can balanced evidence from two frozen pointers repair role direction without promoting background words?

Use the F672 TinyStories and E5 contextual pointers unchanged. Recompute each score from the same features. Verify the cached feature hashes and reproduce the original F672 ID and strength bytes. No additional training. Use the original study and new-name panels. Keep the confirmation pairs separate.

## Design

Divide each reader’s three logits by the respective median margin of the true token over the strongest other token in the F668 eight-piece training clauses. This uses training answers only. Average the two sources equally per token. Require positive calibration margins.

Compare three combinations. Free selects independent winners of these scores exactly as in F672. Bound chooses one entire clause by the sum of the three winning calibrated scores and sends its winners together. Locate uses the E5 scores alone to choose a clause and both readers within the clause. No wording, answer or placement controls the switch. Pass three ID and FP16 score pairs. Locate needs a separate FP32 clause priority for its parent decision, so charge 16 bytes there. Bound recomputes the priority from stored FP16 strengths. Use leftmost ties. Reproduce the individual native outputs as controls. Compare with a flat implementation and require agreement after reloading all bytes.

Use the [frozen gates](../../EVENT_SUMMARIES.md). Require a candidate to beat both F672 readers on total 64-piece exact transfers. Count complete groups, wrong clause, new actors and role similarity separately. Prefer the smaller message, then the highest minimum held 64 group score, then earlier listed arm. This is one event type and two feature sources. Record failures before trying an alternative. Cap this study at 45 minutes.

## Results on the supplied node

Exact means all three identities were right. The extra column uses 12 different people in short clauses, with no additional learning. The last two columns count long cases. All inside requires every selected word to come from the actual transfer. Lucky means a correct triple included at least one choice from elsewhere.

| Input | Checks /18 | Exact 8 /12,288 | Exact 64 /98,304 | Extra /8,448 | All inside | Lucky |
|---|---:|---:|---:|---:|---:|---:|
| Free | 18 | 12,277 | 97,976 | 8,288 | 98,062 | 2 |
| Bound | 18 | 12,277 | 98,216 | 8,288 | 98,304 | 0 |
| Locate | 18 | 12,277 | 98,216 | 8,288 | 98,304 | 0 |

### Where roles survived

Complete groups require all four role and mention-order variants. Each cell in the next table counts groups, with the short columns first and the withheld long locations last.

| Input | Familiar /1,536 | New verbs /768 | Shifted /768 | Familiar /3,072 | New verbs /1,536 | Shifted /1,536 |
|---|---:|---:|---:|---:|---:|---:|
| Free | 1,536 | 757 | 768 | 3,072 | 1,514 | 1,489 |
| Bound | 1,536 | 757 | 768 | 3,072 | 1,514 | 1,536 |
| Locate | 1,536 | 757 | 768 | 3,072 | 1,514 | 1,536 |

### Separate matching test

Compare each saved event with two opposite-word-order alternatives, using the number of equal role IDs. Require all four choices to beat their reversals strictly. A match can succeed without an exact triple. Shuffled and reversed refer to the exact answer test at 64.

| Input | Groups 8 /3,072 | Groups 64 /24,576 | Exact 16 /24,576 | Exact 32 /49,152 | Shuffled 64 | Reversed 64 |
|---|---:|---:|---:|---:|---:|---:|
| Free | 3,061 | 24,485 | 24,547 | 49,061 | 57 | 8 |
| Bound | 3,061 | 24,488 | 24,554 | 49,108 | 58 | 8 |
| Locate | 3,061 | 24,488 | 24,554 | 49,108 | 58 | 8 |

## Complementary evidence

All three methods passed the 18 primary checks. Bound won on the registered size and worst-group rule. The median training margins for the local pointer were 7.683, 10.172 and 7.805. For E5 they were 5.928, 10.176 and 5.970. The two sets of three rescaled scores get equal weight regardless of verb, actor or location. A leaf first copies the top word for each role. The sum of the three stored strengths determines which whole record survives each merge. Internal nodes never call a language model. The only learned input is the score of each role for each word, fitted previously under F672.

**At 64, the 12-byte Bound method got 98,216/98,304 right.** It gained 7,330 and lost zero relative to E5 alone. A paired interval for the difference was +6.89 to +8.02 percentage points over 2,000 actor-pair resamples. Relative to the local reader it gained 59,060 and lost 29. Changing independent decisions to one winning clause gained 240 and lost zero. All 98,304 winning records came from the right clause. Using a separate E5 priority in Locate cost another four bytes and produced byte-identical role records at all four lengths.

The remaining 88 errors all involved “took”. They represent the same 11 isolated failures placed at eight locations. On the additional actors, 160 short failures remained on this verb. This is evidence of a useful division of labor between contextual scores. We did not train a router, a natural language generator or a recursive Transformer in this step. The payload saving excludes the two encoders and neither writer can preserve multiple simultaneous facts in one winning triple.

## Verification and reproduction

All original frozen feature and pointer hashes matched. Every F672 contextual ID and strength was reproduced before combination. We checked recursive selection against a flat scan, including synthetic ties, independently decoded role bytes and recounted all gates. The topic CUDA tests passed before and after. The study actor pairs have now influenced design. Use the reserved pairs and a fresh fit for confirmation. Keep this result scoped to eight-piece segmentation, a small vocabulary and one transfer per passage.

Run `make all OUT=/fresh/fusion` after F672. The original used local mirrors through ROOTS, INPUT, E5 and POINTER, then `make check`, admission under `events673`, and `make fit audit`. The fit target calibrates and evaluates the frozen pointers. [Archive](/home/user/data/research/llm-fundamentals/exp_00673/001_fusion/) · [Offline reader comparison](/home/user/data/research/llm-fundamentals/2027-01-02-events/index.html) rebuilt with `make gallery`.
