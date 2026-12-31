# F547 · Normalize the final key once when storing a passage

**Address, prediction and precision tests passed.**
[Plan](../tasks/00535-recsa-unitkey.md) · [Checks](../tasks/00535-recsa-unitkey.json)
· [Scores](/home/user/data/research/llm-fundamentals/exp_00547/001_unitkey/verified.json)
· [Search](../dev/recsa_unitkey_search.py) · [Reader](../dev/recsa_unitkey_read.py)

Dividing each summed key by its length **at write time** gave
163 more first hits and 132 more correct two-record sets on 3,072
queries. The frozen reader saved an additional .00333 bits per
subword when the source was present. The change needed no extra
query scores, vectors or learned parameters.

For each 128-ID record, F370 embeds the first and second 64 IDs
separately. The old rule adds their unit vectors. The sum is
longer when the halves agree. The original ranking therefore
gave extra credit to a positive match with an internally similar
record. Unit keeps the direction and removes this source of
variation. Displaced assigns a different record's length.

## Retrieved passage

Each TinyStories question has a real source in one of two
49,152-record banks. Count correct addresses there. Rank 192
visited records after 1,150 internal comparisons, 1,342 total.
The 16-record control revisits only Sum's leading 16 candidates.

| Ranking | First | First two | First eight |
|---|---:|---:|---:|
| Sum | 745 | 977 | 1,314 |
| Displaced | 780 | 986 | 1,366 |
| **Unit** | **908** | **1,109** | **1,400** |
| Exact normalized, same visits | 908 | 1,109 | 1,400 |
| Exact normalized, within 16 | 907 | 1,107 | 1,384 |
| Sum, full scan | 816 | 1,073 | 1,511 |
| Exact normalized, full scan | 1,022 | 1,257 | 1,669 |

Unit gained 163 [133, 193] first hits over Sum and 128 [96, 160]
over Displaced. Correct finalist inclusion improved by 132
[106, 160] over Sum. FP16 storage after normalization agreed with
the ordered FP64 pair in **6,141 of 6,144** trials across both
banks. Matching counts mask three changed decisions. Almost all
the address gain was already available in the top 16. The full
scan uses 49,152 comparisons. It is a separate diagnostic.

## Prediction after an interruption

Keep 128 IDs of earlier text, skip 96, observe 96, forecast 32
with prior outcomes visible. The reader combines Recent with
one forecast per selected passage using [F524 Utility](../00524-recsa-utility/README.md).
Positive numbers mean bits saved per subword versus Recent. Each
support condition includes 3,072 stories. Harm counts complete
32-ID continuations costing more than Recent.

| Pair selection | Present | Missing | Harmed present / missing |
|---|---:|---:|---:|
| Sum | .03103 | .00446 | 1,664 / 2,071 |
| Displaced | .03019 | .00463 | 1,621 / 2,067 |
| **Unit** | **.03436** | **.00458** | **1,568 / 2,057** |
| RareKeys, different search | .03676 | .00604 | 1,620 / 2,048 |

The gain over Sum was .00333 [.00193, .00477] present, .00011
[−.00061, .00086] missing and .00172 [.00088, .00260] balanced.
The advantage over Displaced was .00417 [.00259, .00585] present.
The gap to RareKeys was −.00240 [−.00541, .00064] present.
Unit and Sum selected different unordered pairs 1,541 times
present and 1,656 missing. A majority of individual missing
stories still lost probability.

## Work and verification

Storage remains 256 bytes per folded key, plus existing tree
and record storage. We perform one extra normalization per record
at write time. This experiment prices each observed 32-ID tile
separately. Counting the Recent reference and both candidates
costs 1,557 input positions and 352 projections per question before
sharing. Reuse across the three methods reduced distinct candidate
forecasts from 36,864 to 19,237 plus partial-batch padding. See
[F546](../00546-recsa-sharedprice/README.md) for faster reading.
This experiment measured no speed.

Run `make test preflight` using the [Makefile](Makefile) on the
RTX 4090. Inspect and admit, then `make run verify`. Both development
suites passed. Fresh replay reproduced all forecasts exactly. The
[CPU audit](../dev/audit547.py) verified candidate ranks including
both scans, both banks, causal posterior prices, paired 5,000-draw
bootstrap within shard, counts and outcomes. These are reused open
questions. The direction-only advantage was first seen in F545.
The same-score-count improvement needs confirmation on new stories
and on a changing index.
