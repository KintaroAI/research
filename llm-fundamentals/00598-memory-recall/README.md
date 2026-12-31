# F598 · Return to an activity after other writes

[Plan](../tasks/00586-memory-recall.md) · [Checks](../tasks/00586-memory-recall.json) · [Explore the actual returns](/home/user/data/research/2026-12-31-frozen/recall.html)

**The learned key found 1,024/1,024 familiar records and 924 with new words. Four stored word IDs supported 77 and 61 complete scenes out of 128.** The familiar arm passed every gate. On new words, 100 missing addresses cost the learned system its 98% retrieval target. Separately, even with perfect addresses the compressed reader lost 22 complete scenes relative to English in the new vocabulary.

## What was tested

Each of two streams held 32,768 associations. A describes which object is in which box, B which person has each box. A and B pass separately through the frozen F596 paired596 writer. During each 128-write visit we bury two competing associations with identical word bags at least 32 writes before the return. The next visit flips the owner assignment for the same cue. At each return, reverse the cue clauses and change “is in” to “lies in”. Ask about both objects under both assignments. All eight answers across the two visits must be correct to complete a scene.

One active context. Qwen2.5-3B-Instruct stays frozen. The current cue is a weighted representation of four words in a fixed prompt. The archived payload is either four weighted vectors or their top word IDs with the same framing. The learned address uses selected pairs, the literal control uses the known clause structure. Each index includes all previous writes. No scene IDs, candidate lists, or English transcripts reach the deployed reader. Each return is independent. The two supplied-history controls do get correct records.

## Scores

Rows compare the correct name logit with the other name, with ties wrong. Top is exact unrestricted first-token agreement. Opposite counts complete scenes on conflicting clause order. Strict requires the right record as well as the right answer. A miss leaves just the current cue and question, so guesses can still score on rows.

| Familiar | Exact record /1,024 | Rows | Top | All eight /128 | Opposite /66 | Strict rows | Strict scenes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Supplied English | given | 940 | 943 | 84 | 25 | — | — |
| Supplied soft | 1024 | 925 | 919 | 77 | 24 | 925 | 77 |
| Literal key, soft | 1024 | 925 | 919 | 77 | 24 | 925 | 77 |
| Learned key, soft | 1024 | 925 | 919 | 77 | 24 | 925 | 77 |
| Learned key, IDs | 1024 | 925 | 919 | 77 | 24 | 925 | 77 |
| Word bag | 512 | 506 | 506 | 0 | 0 | 461 | 0 |
| Product sign, 96 bits | 680 | 780 | 606 | 31 | 9 | 611 | 31 |
| Last write | 0 | 496 | 54 | 0 | 0 | 0 | 0 |

| Replacement words | Exact record /1,024 | Rows | Top | All eight /128 | Opposite /66 | Strict rows | Strict scenes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Supplied English | given | 948 | 951 | 86 | 28 | — | — |
| Supplied soft | 1024 | 851 | 856 | 64 | 12 | 851 | 64 |
| Literal key, soft | 1024 | 851 | 856 | 64 | 12 | 851 | 64 |
| Learned key, soft | 924 | 824 | 779 | 60 | 12 | 774 | 60 |
| Learned key, IDs | 924 | 829 | 781 | 61 | 12 | 779 | 61 |
| Word bag | 512 | 519 | 520 | 0 | 0 | 427 | 0 |
| Product sign, 96 bits | 20 | 509 | 14 | 0 | 0 | 14 | 0 |
| Last write | 0 | 509 | 54 | 0 | 0 | 0 | 0 |

Holding A or B fixed produced zero complete scenes in both streams. Familiar soft lookup gained 60.16 percentage points in complete scenes over the bag or last write (paired scene bootstrap 95% interval 51.56 to 68.75). The new-word gain was 46.88 points (38.28 to 55.47). Against supplied soft, the corresponding differences were zero and −3.13 (−6.25 to −0.78). Against ID storage the differences were zero and −0.78 (−2.34 to 0). These intervals fit the five-point storage tolerance for this task. The replacement pool was unseen by the selector during fitting. Qwen may know every word.

## Space, work and verification

* At 32,768 B records, four int32 IDs cost 512 KiB and four 2,048-dimensional BF16 vectors cost 512 MiB. This 1,024-fold ratio excludes keys, timestamps, tree overhead, fixed prompts and model. The current input still uses continuous vectors.
* Learned index mean/max nodes for a read were 14.39/17 and 14.27/17, for an insert 13.97/18 and 13.94/18. Fixed-width addresses and AVL balancing give logarithmic lookup per request. No change to dense attention. English used 51 positions, compact prompts 37 with history and 29 on misses.
* Evaluation took 58.46 s for both streams and all conditions, peak allocated 7.46 GB on a 4090. No parameter updates. The initial pilot tried to score new names using a familiar-only table. After switching to the actual two names, both disjoint 32-scene pilots passed. English and supplied soft completed 16 and 24 familiar, 21 and 16 replacement scenes. All literal lookups were exact, word bags found half.
* Exact replay matched every address, stored value digest, prediction and metric. [Independent audit](../dev/memory_recall_audit.py) reconstructed chronology and answers from the saved logs. Chromium checked 16,384 interactive decisions. The shared F590 reader environment and F596 writer are required. Seeds 598 and 1598. Revision `ed1b0ffe`, integrated tag `exp/00598`. Only open data.

[Stream](../dev/memory_interruptions.py) · [Reader](../dev/memory_recall.py) · [Files](/home/user/data/research/llm-fundamentals/exp_00598/001_recall/)

```sh
export OUT=$(mktemp -d)
make test pilot run verify audit
# With canonical data for F590 through F598
make page
```
