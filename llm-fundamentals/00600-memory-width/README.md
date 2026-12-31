# F600 · When two wrong choices give the right answer

[Plan](../tasks/00588-memory-width.md) · [Checks](../tasks/00588-memory-width.json) · [Interactive attention maps](/home/user/data/research/2026-12-31-frozen/width.html)

**The original fit got every binary answer right and every first box wrong on familiar words. With four boxes it got 1,185/2,048. A positive start gave 2,040.** Both the predicted shortcut and its repair passed the planned tests. The most informative result came from a follow-up. Keeping the original positive scores and just following each strongest match on continuous inputs solved **17,408/17,408** questions. The evidence for needing to learn these six coefficients disappears under this control.

## Why the binary answer hid the failure

The question picks an object, A links objects to boxes, B links boxes to owners. In a two-box world the helper can avoid the requested object, then avoid the owner of the other box. It will return the correct owner. On familiar words the zero-start fit ranked the true A clause first **zero times**. Even forcing the correct first clause, its second attention ranked the correct B clause first zero times. This held for every width.

The usual readout sums contributions from every possible path. At larger widths two avoidance steps can still favor the true owner. With ideal uniform probabilities over every incorrect choice, the target receives 1/(K−1) while any other receives (K−2)/(K−1)². The advantage shrinks to 1/(K−1)². Real scores vary. By eight choices this fit got only 837 of 4,096 answers right, with no complete panels.

## One change to the fit

Train on exactly F599's 4,058 usable answers to binary questions from frozen Qwen2.5-3B-Instruct, full-batch Adam at 0.05 for 512 steps. Vary all six initial values together, zero versus +0.1 versus −0.1. No supervision on intermediate choices. Two coefficients weight cosine similarities of query and A slots. Four more combine the four cross-slot cosines between each A and B clause. Qwen gets the same compact evidence as the default fit. Its scores require unrestricted first-token agreement.

A positive start favors similar items. The query-to-object and color-to-color coefficients ended at +5.03 and +4.95, versus −5.25 and −5.00 from zero. Negating the zero fit also recovered the same four-way answer count. We cannot attribute the effect to a unique learned rule.

Both records are supplied. In every panel B has a different listing position for every color. Independently cycle the object assignment, the owner assignment or both. Ask about every object under all four changes. There are 128 panels per width and vocabulary, seeds 600 and 1600 plus width. Only the original binary pairs are explicitly held out from the fitting pairs. Larger sets may contain familiar pairs. Replacement words were unseen by the selector during training.

## Answers and complete panels

Each cell gives correct answers / complete panels. Denominators for answers appear in column headings. A panel requires 4K correct answers. A tie in a required choice fails. IDs use the largest-weight word for each B slot. Both soft uses continuous A and B with no intermediate token decoding. In that case only the final answer slot is mapped to the nearest of 32 name embeddings. Rotating B color vectors keeps the full set of words while breaking the bindings.

| Familiar | 2 · 1,024 | 3 · 1,536 | 4 · 2,048 | 8 · 4,096 |
|---|---:|---:|---:|---:|
| Qwen | 868 / 55 | 1384 / 58 | 1781 / 32 | 3142 / 1 |
| Exact ID | 1024 / 128 | 1536 / 128 | 2048 / 128 | 4096 / 128 |
| Position | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Zero start | 1024 / 128 | 1195 / 20 | 1185 / 0 | 837 / 0 |
| −0.1 start | 1024 / 128 | 1202 / 21 | 1191 / 0 | 841 / 0 |
| Negate zero fit | 1024 / 128 | 1532 / 126 | 2040 / 124 | 4077 / 118 |
| Before fit +0.1 | 662 / 10 | 664 / 0 | 685 / 0 | 626 / 0 |
| After fit +0.1 | 1024 / 128 | 1532 / 126 | 2040 / 124 | 4083 / 121 |
| Both soft +0.1 | 1024 / 128 | 1532 / 126 | 2040 / 124 | 4083 / 121 |
| Both soft zero | 1024 / 128 | 1195 / 20 | 1185 / 0 | 837 / 0 |
| Rotate colors | 0 / 0 | 2 / 0 | 2 / 0 | 4 / 0 |
| Shuffle 599 | 578 / 2 | 561 / 0 | 628 / 0 | 698 / 0 |
| Shuffle 600 | 747 / 16 | 823 / 1 | 878 / 0 | 879 / 0 |
| Shuffle 601 | 467 / 0 | 473 / 0 | 447 / 0 | 450 / 0 |
| Greedy IDs | 1024 / 128 | 1536 / 128 | 2048 / 128 | 4096 / 128 |
| Greedy vectors | 1024 / 128 | 1536 / 128 | 2048 / 128 | 4096 / 128 |
| Fixed 10, vectors | 1024 / 128 | 1536 / 128 | 2048 / 128 | 4096 / 128 |
| Greedy, rotated | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

| Replacements | 2 · 1,024 | 3 · 1,536 | 4 · 2,048 | 8 · 4,096 |
|---|---:|---:|---:|---:|
| Qwen | 744 / 21 | 1252 / 33 | 1631 / 17 | 2942 / 0 |
| Exact ID | 937 / 105 | 1427 / 99 | 1851 / 76 | 3824 / 60 |
| Position | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Zero start | 1010 / 121 | 1167 / 20 | 1065 / 0 | 750 / 0 |
| −0.1 start | 1010 / 121 | 1173 / 21 | 1071 / 0 | 752 / 0 |
| Negate zero fit | 1010 / 121 | 1510 / 115 | 2022 / 115 | 4058 / 110 |
| Before fit +0.1 | 629 / 4 | 619 / 0 | 680 / 0 | 699 / 0 |
| After fit +0.1 | 1016 / 124 | 1521 / 120 | 2026 / 117 | 4064 / 112 |
| Both soft +0.1 | 1024 / 128 | 1536 / 128 | 2048 / 128 | 4094 / 127 |
| Both soft zero | 1019 / 125 | 1191 / 22 | 1121 / 0 | 804 / 0 |
| Rotate colors | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Shuffle 599 | 617 / 3 | 553 / 0 | 672 / 0 | 834 / 0 |
| Shuffle 600 | 626 / 3 | 719 / 0 | 767 / 0 | 827 / 0 |
| Shuffle 601 | 499 / 0 | 511 / 0 | 470 / 0 | 414 / 0 |
| Greedy IDs | 1016 / 124 | 1522 / 121 | 2026 / 117 | 4066 / 113 |
| Greedy vectors | 1024 / 128 | 1536 / 128 | 2048 / 128 | 4096 / 128 |
| Fixed 10, vectors | 1024 / 128 | 1536 / 128 | 2048 / 128 | 4096 / 128 |
| Greedy, rotated | 6 / 0 | 3 / 0 | 8 / 0 | 10 / 0 |

The positive fit retained all binary answers. It chose the right first clause on 2,042/2,048 familiar four-way questions. Its answer gain over zero was 41.75 percentage points (paired 95% interval 38.92 to 44.58), over the untrained soft distribution 66.16 (64.50 to 67.63), over the mean shuffle 67.82 (66.80 to 68.83) and over Qwen 12.65 (10.64 to 14.65). Exact ID matching remained ahead by 0.39 (0.10 to 0.78). With replacement words the gain over the exact rule was 8.54 (6.59 to 10.69). Exact matching abstains when a word was lost. Bootstrap 5,000 paired panels, seed 6000.

## A simpler explanation

[Follow-up design](../tasks/00588-memory-width-greedy.md) · [Greedy readout](../dev/memory_width_greedy.py) · [Full comparisons and intervals](/home/user/data/research/llm-fundamentals/exp_00600/001_width/greedy/results.json)

This comparison was added after seeing the rankings. The untrained +0.1 scores put the right item first and ranked its owner first given the item on **all 17,408 questions**. A nearly uniform mixture of paths lost many answers. Use the winning A clause to choose one B clause, or simply sharpen both distributions by fixing all six coefficients at 10. Both rules recovered every answer with continuous vectors, including eight familiar four-way questions the learned version missed. Greedy gained 0.39 percentage points (0.10 to 0.78) on that comparison. Rotating colors reduced greedy to 27/17,408. The writer clearly preserved useful bindings.

The name dictionary matters. Of 75 errors recovered on replacement words by switching the positive fit to continuous B, 74 used the same final clause. This mainly helped decode the name. These are summaries anchored in pretrained word embeddings, one known relation per sentence. The writer and embeddings have already learned. Nothing here requires a new emergent vocabulary. A greedy implementation can compare K first clauses and K second clauses. Here we logged all K² paths to verify them. These tests do not include the cost or failure rate of finding the two records.

## Checks and reproduction

All 2,176 pilot reference joins and literal prompts passed. No position-only successes. The worst-width word accuracy was 100% familiar and 97.56% replacement. Supplying the correct clause gave perfect continuous name decoding. A separate follow-up pilot checked wrong bindings, ties and greedy recovery before reuse. All primary and follow-up choices replayed exactly. [Independent audit](../dev/memory_width_audit.py) reconstructed attention from the queries, checked all 6,528 stored maps, roles, panel scores and paired intervals, rejecting 18 deliberate corruptions. The follow-up independently recounted all logged paths on CPU. Chromium checked 6,528 displayed calculations and four viewport widths.

Main run 97.76 s on a 4090, 4.47 s refitting, peak 6.98 GB. The compact Qwen prompts used 21 + 8K positions. F590 environment, F596 paired596 and F599 labels and fit required. Primary revision `b113971b`, follow-up `2b643b46`, integrated tag `exp/00600`. Open probes only.

[Panels](../dev/memory_panels.py) · [Alternatives](../dev/memory_alternatives.py) · [Runner](../dev/memory_width.py) · [Files](/home/user/data/research/llm-fundamentals/exp_00600/001_width/)

```sh
export OUT=$(mktemp -d)
make test pilot run verify audit
make greedy-pilot greedy-run greedy-verify
# Given canonical data
make page
```
