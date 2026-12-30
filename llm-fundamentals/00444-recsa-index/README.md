# F444 · A small index missed five of the full scan’s wins net

**Both claims negative.** [Plan](../tasks/00432-recsa-index.md) · [Setup](../tasks/00432-recsa-index.json)
· [Tree](../dev/recsa_partition.py) · [Experiment](../dev/recsa_index.py)
· [Tests](../dev/test_recsa_index.py) · [Audit](../dev/audit444.py)
· Source `7517680c` · `exp/00444`
· [Scores](/home/user/data/research/llm-fundamentals/exp_00444/001_index/verified.json)

**At 16K the content tree used 18.83% of the scan comparisons,
recovered 32 of 42 correct groups by count and solved 12 pairs
versus 17.** We required 34 groups and 13 pairs. It beat chronological
grouping on finding addresses in this panel, with little separation
from shuffling.

## Keep two trees for two different jobs

[F441](../00441-recsa-locate/README.md) ranked every detected mention
before opening the winning group inside chronological attention.
Here a separate balanced binary tree ranks eligible contexts using a
beam of eight. The chronological reader stays fixed. Group uses a median
split along the line between two distant keys. Time and Shuffle keep
contiguous and permuted order, respectively. All use normalized mean
summaries with the exact original keys at the leaves. Reuse F441 outputs
when a batch receives exactly the same group in both pairs.

| Length | Index | Gap comparisons | Right group | Gap wins | Intact wins |
|---|---|---:|---:|---:|---:|
| 4K | Scan | 18,005 | 60 | 26 | 73 |
| | Time | 10,790 | 51 | 23 | 74 |
| | Shuffle | 10,821 | 57 | 25 | 72 |
| | Group | 10,810 | 56 | 24 | 74 |
| 16K | Scan | 81,706 | 42 | 17 | 72 |
| | Time | 15,393 | 20 | 8 | 70 |
| | Shuffle | 15,408 | 30 | 10 | 71 |
| | Group | 15,384 | 32 | 12 | 74 |

Counts span 128 open story pairs per row and placement. Both edits
must win. At 16K Group found 12 more correct groups than Time [2, 22]
and two more than Shuffle [−8, 13]. The corresponding paired changes
in wins were +4 [−1, 10] and +2 [−4, 9]. Versus the exhaustive scan
it lost five wins [−10, −1]. Intervals are 95% paired bootstrap
estimates from 5,000 draws. No advantage over both controls.

With m candidate mentions this tree scores at most
16 × ceil(log₂ m) vectors per query. This excludes forming keys,
building the index and running the language model. We rebuilt each
index once for its single visible question at O(m log m) construction
work for fixed width. This test gives no online update or timing result.

## Reproduction

Use the [Makefile](Makefile) on GPU 0 with F441 and its inputs,
F146 CACHE and a fresh OUT. Run `make test preflight`, inspect and
admit, then `make run verify`. Fixed a preflight argument error before
admission. Verified all four scan score arrays, reader controls,
known trees and exact agreement on fresh-process replay. A separate
CPU traversal reconstructed all 1,536 searches, costs, paired answers
and decisions. Both development suites passed. One locator and reader,
single shuffling seed, reused development names and one intervention site.
