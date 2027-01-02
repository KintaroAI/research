# F672 · Separate role selection from copying identities

**Verified partial result** · 2 January 2027 · **Source** `exp/00672` (code `8a299fe9`) · [Plan](../tasks/00660-event-pointer.md) · [Campaign](../../EVENT_SUMMARIES.md)

Can three learned attention queries assign the right roles to actual words across constructions, including unfamiliar names?

Use each F671 frozen word or contextual feature source. Score every word separately for giver, item and recipient using a shared linear map of normalized token states. Supply no candidate masks, sentence labels, query names or event locations. Each role passes only its winning token ID and score up the tree. This is a supervised extractive control with a fixed max merge.

## Design and limits

Reuse the verified F668 split, seed 672 and random length batches of 128. Fit three queries per source for 2,000 AdamW updates at 0.003. Use the summed negative log probability of the three identity labels over the entire passage, including any repeated mention. The fit sees no gold location. Include 500-update readings. Do not fit the merge. At inference round scores to FP16 before comparison, use exact uint16 word IDs, keep the left occurrence on ties. Three ID and score pairs cost 12 bytes at every node. Decode the three IDs directly. A fixed map from raw IDs to words is permitted. No article, grammar rules or decoder at inference.

Require the same [event thresholds](../../EVENT_SUMMARIES.md) on learned transfers, with explicit qualification as an extractive design. Count all three winners inside the correct clause separately to expose accidental filler matches. Check exact identity, identical score ties, shuffled and reversed roles, stored-wire fidelity and a second flat argmax scorer. Require selection to respond to name reversals, with an independent value-only swap at fixed scores. A lexical score alone cannot consistently change its ranking when only name order changes. Compare local match using role-by-role identity agreement independently.

As a separate check with no training, use 12 additional names at eight pieces from F271, replacing Nemo by Andy because E5 splits Nemo. Use Tommy, Benny, Teddy, Sammy, Fred, Andy, Freddy, Remy, Peter, Jerry, Mimi and Lisa. Require one-to-one tokenization and test all 66 pairs, eight objects, four families and four variations per family. Keep the 80 reserved pairs sealed. No general claims about solving multi-event inputs or arbitrary text. Cap at 45 minutes.

## Results on the supplied node

Exact means all three identities were right. The extra column uses 12 different people in short clauses, with no additional learning. The last two columns count long cases. All inside requires every selected word to come from the actual transfer. Lucky means a correct triple included at least one choice from elsewhere.

| Input | Checks /18 | Exact 8 /12,288 | Exact 64 /98,304 | Extra /8,448 | All inside | Lucky |
|---|---:|---:|---:|---:|---:|---:|
| TinyStories words | 0 | 4,192 | 504 | 576 | 624 | 304 |
| TinyStories contextual | 3 | 10,827 | 39,185 | 7,306 | 40,145 | 1,231 |
| E5 words | 0 | 4,160 | 248 | 1,024 | 608 | 88 |
| E5 contextual | 14 | 11,361 | 90,886 | 7,736 | 98,297 | 0 |

### Where roles survived

Complete groups require all four role and mention-order variants. Each cell in the next table counts groups, with the short columns first and the withheld long locations last.

| Input | Familiar /1,536 | New verbs /768 | Shifted /768 | Familiar /3,072 | New verbs /1,536 | Shifted /1,536 |
|---|---:|---:|---:|---:|---:|---:|
| TinyStories words | 0 | 0 | 0 | 0 | 0 | 0 |
| TinyStories contextual | 1,536 | 767 | 31 | 580 | 290 | 8 |
| E5 words | 0 | 0 | 0 | 0 | 0 | 0 |
| E5 contextual | 1,536 | 158 | 768 | 3,072 | 315 | 1,536 |

### Separate matching test

Compare each saved event with two opposite-word-order alternatives, using the number of equal role IDs. Require all four choices to beat their reversals strictly. A match can succeed without an exact triple. Shuffled and reversed refer to the exact answer test at 64.

| Input | Groups 8 /3,072 | Groups 64 /24,576 | Exact 16 /24,576 | Exact 32 /49,152 | Shuffled 64 | Reversed 64 |
|---|---:|---:|---:|---:|---:|---:|
| TinyStories words | 0 | 0 | 2,164 | 968 | 13 | 504 |
| TinyStories contextual | 2,431 | 10,225 | 18,881 | 30,090 | 29 | 17 |
| E5 words | 0 | 0 | 2,184 | 784 | 5 | 248 |
| E5 contextual | 2,462 | 19,696 | 22,722 | 45,444 | 59 | 5,629 |

## What failed?

**E5 copied seven template types perfectly.** Across the 98,304 long passages it solved all 86,016 cases of those seven types. On “took”, 4,870/12,288 were correct. The object always survived. The source of the transfer is the person after “from”, even if the recipient initiated the action. The two names were reversed on 5,629 rows. At eight, the corresponding verb scored 609/1,536, versus 1,536/1,536 with the local contextual reader. Look for complementary information without a special case for the verb.

**The smaller causal model loses the sentence.** At 64 it took every answer from the transfer only 40,145 times. In the 1,231 correct answers that borrowed from outside the transfer, a repeated identity can mask an error. The contextual E5 pointer made only seven excursions and none scored as correct. Assignment inside the clause and finding that clause are different problems.

**Identity transfer is possible.** TinyStories contextual got all 4,224 familiar-wording transfers with new names and 5,275/5,280 across the first five templates. E5 contextual solved 7,736/8,448 across all eight, including 2,112/2,112 double-object and passive cases. These names were new to the small fit. Pretraining exposure remains possible. In the eight-piece value intervention the two scores for correct transfers after switching the name values and switching the target together stayed exactly 10,827 and 11,361. Keeping the old target gave 11 and 704.

At 500 and 2,000 steps the local contextual writer reached 38.73% then 39.86% at 64. Final E5 contextual reached 92.45%. The strengths are internal ranking scores. They are not calibrated probabilities. All 12 bytes form a typed event, including explicitly assigned output fields. This supervised mechanism cannot retain more than one candidate for each role. It uses a deterministic reduction after contextual extraction and has no test of free-form narratives.

## Verification and reproduction

All controls passed, including actual FP16 ties and the new-name tokenizer check. The four sources came from the pinned F671 files. Every one of the 42,240 distinct leaves was encoded without access to its label. The two models have 768 and 2,304 trainable query coefficients respectively. An independent audit rebuilt the transfers, checked every selected ID from saved bytes and recomputed the gates, pair intervals and controls. Recomputed scores gave identical answers by both a direct maximum and recursive reduction. Only the 12-byte answer is needed to read a transfer. Indices and other details accompany the audit separately. Both CUDA test runs passed.

Run `make all OUT=/fresh/pointer` with the same inputs as F671. We used local mirrors, `make check`, admission under `events672`, then `make fit audit`. [Outputs](/home/user/data/research/llm-fundamentals/exp_00672/001_pointer/) include checkpoints, answers, bytes, selected locations, controls, per-wording scores, audit and hashes. `make gallery` rebuilds [the offline comparison](/home/user/data/research/llm-fundamentals/2027-01-02-events/index.html) from the archives.
