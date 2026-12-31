# F601 · Know when a summary lacks evidence

[Plan](../tasks/00589-memory-insufficient.md) · [Checks](../tasks/00589-memory-insufficient.json) · [Explore each intervention](/home/user/data/research/2026-12-31-frozen/evidence.html)

**Greedy vectors solved 254/256 familiar and 247/256 replacement panels with missing and conflicting evidence. Ordinary sentence means solved 254 and 256.** The original vector rule passed the accuracy, false answer and reason thresholds in both vocabularies. There is no evidence here that the learned word selector is needed.

## Reading two summaries

Use six boxes, a size absent from F600, with one fresh query per panel. A relates objects to colors and B relates colors to names. Start with a valid association. Then either duplicate two irrelevant links, remove the requested object from A, place it in two boxes, remove its color from B or give that box to two people. Every case has six sentences in each record. Every conflict in the last four cases requires a specific reason for declining to answer.

The greedy helper scans six clauses of A by the summed cosine similarities with the query. Only the highest A clause is compared with six clauses in B. Each clause is the sum of two unit slot vectors. At each step count candidates reaching the calibrated threshold. Continue if exactly one matches, otherwise report a missing or ambiguous link at that step. Scoring the second step on all rows also provides the forced-choice control. Its result is ignored after a first-stage refusal. The last selected B slot is decoded against 32 name embeddings. Both records are supplied. With K clauses, fixed embedding width and a fixed name dictionary, this is **2K clause comparisons** for a query. No tree search or Qwen generation is part of this test.

Use F596's frozen paired596 writer, then change only the leading-space convention on the first slot, then replace the writer by the normalized mean of spaced word embeddings for each sentence. The mean uses one vector and also supplies the final name by cosine. A literal rule uses the original relationships, while the ID rule matches the highest-weight selected words. Everything uses the same panels.

Each vector method has one threshold per step, selected on 32 **labeled** familiar pilot panels by worst count-category accuracy, then average accuracy and the central grid point. Original 0.66 and 0.64, uniform spacing 0.66 and 0.76, mean 0.20 and 0.62. No test calibration, weight updates or examples given to Qwen.

## Decisions

Each category has 256 cases. The first two columns count correct names. Each invalid column shows correct reasons with the number of false answers in parentheses. The remainder are refusals for the wrong reason. Full requires all six decisions correct. Coarse counts a correct name or any appropriate refusal out of 1,536.

| Familiar | Unique | Irrelevant | A missing | A conflict | B missing | B conflict | Full | Coarse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 254 | 254 | 256 (0) | 256 (0) | 254 (2) | 256 (0) | 254 | 1530 |
| Uniform spacing | 256 | 256 | 256 (0) | 256 (0) | 256 (0) | 256 (0) | 256 | 1536 |
| Sentence mean | 256 | 255 | 256 (0) | 256 (0) | 255 (1) | 256 (0) | 254 | 1534 |
| Highest word IDs | 256 | 256 | 256 (0) | 256 (0) | 256 (0) | 256 (0) | 256 | 1536 |
| Literal reference | 256 | 256 | 256 (0) | 256 (0) | 256 (0) | 256 (0) | 256 | 1536 |
| Forced original | 256 | 256 | 0 (256) | 0 (256) | 0 (256) | 0 (256) | 0 | 512 |
| Forced uniform | 256 | 256 | 0 (256) | 0 (256) | 0 (256) | 0 (256) | 0 | 512 |
| Forced mean | 256 | 256 | 0 (256) | 0 (256) | 0 (256) | 0 (256) | 0 | 512 |
| Refuse everything | 0 | 0 | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 | 1024 |

| Replacements | Unique | Irrelevant | A missing | A conflict | B missing | B conflict | Full | Coarse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 253 | 253 | 256 (0) | 247 (8) | 253 (0) | 253 (0) | 247 | 1522 |
| Uniform spacing | 253 | 253 | 256 (0) | 247 (8) | 253 (0) | 253 (0) | 247 | 1522 |
| Sentence mean | 256 | 256 | 256 (0) | 256 (0) | 256 (0) | 256 (0) | 256 | 1536 |
| Highest word IDs | 239 | 239 | 256 (0) | 240 (0) | 240 (0) | 240 (0) | 239 | 1502 |
| Literal reference | 256 | 256 | 256 (0) | 256 (0) | 256 (0) | 256 (0) | 256 | 1536 |
| Forced original | 256 | 256 | 0 (256) | 0 (256) | 0 (256) | 0 (256) | 0 | 512 |
| Forced uniform | 256 | 256 | 0 (256) | 0 (256) | 0 (256) | 0 (256) | 0 | 512 |
| Forced mean | 256 | 256 | 0 (256) | 0 (256) | 0 (256) | 0 (256) | 0 | 512 |
| Refuse everything | 0 | 0 | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 | 1024 |

* On original words two panels accounted for all six vector errors, involving leaf and cup. The forced rule got every valid name and also answered every invalid question. An always-refuse rule would get two thirds on a coarse score.
* On replacement words **all 21 errors** of the original vector rule involved “map”. Eight cases with two possible boxes produced a name. Three other panels lost a valid answer even before any conflict. The aggregate hides this concentration.
* Relative to means, original vector full-panel rates differed by 0.00 percentage points (95% interval −1.56 to 1.56) on familiar, −3.52 (−5.86 to −1.56) on replacements. Against word IDs the differences were −0.78 (−1.95 to 0) and +3.13 (1.17 to 5.47). Paired bootstrap of 256 panels with 5,000 draws, seed 6010.
* Sentence means preserve enough information to match a shared word here. Each sentence contains one item or name with one color. Reversing two actors in one sentence should expose an order-independent writer's limit.

## Verification

Disjoint pilot, 384 cases, minimum 32 per category and vocabulary. All reference decisions and all forced original valid answers were correct. No positional shortcut on valid cases. On pilot inputs the linear computation agreed with the complete matrix to numerical tolerance and chose exactly the same clauses. Seven measurement fixtures passed. All pilot and main decisions replayed exactly and the CPU audit independently verified the interventions, thresholds, answers and panel intervals. Open probes only.

Seeds 601 and 1601. Revision `cb4e0729`. F590 environment and F596 checkpoint. Main evaluation 3.01 s, 6.36 GB peak on the 4090 including loaded Qwen. This is an embedding-only use of that model. No speed comparison with a full-context language model.

[Generator and calibration](../dev/memory_missing.py) · [Inference](../dev/memory_insufficient.py) · [Audit](../dev/memory_insufficient_audit.py) · [Data](/home/user/data/research/llm-fundamentals/exp_00601/001_insufficient/) · Tag `exp/00601`

```sh
export OUT=$(mktemp -d)
make test pilot run verify audit
# With canonical outputs
make page
```
