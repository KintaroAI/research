# F188 · Keeping an exceptional key rescued both sparse readers

**Passed on the synthetic task · 29 December 2026** · Source `exp/00188` · Code `a1875a3f` · [Plan](../tasks/00176-search-exception.md) · [Verified scores](/home/user/data/research/llm-fundamentals/exp_00188/001_exception/verified.json)

**One exception per averaged group was enough to pass all recall
gates with sparse attention throughout.** On the two probes the
first model solved 81 and 84 of 96 complete groups. The other solved
all 96 twice. Using the same number of entries for evenly split
means gave only 1–9 complete groups, and a random exception 3–17.

## Removing one token from an average

This is a text analogue of the [white-ceiling proposal](../../LONG_CONTEXT.md#still-scenes-and-rare-changes).
Keep the qualified [F185](../00185-search-shift/README.md) one-byte
readers frozen. Keep [F180](../00180-search-tiled/README.md) shared
selection in all layers. A tile opens up to four exact leaves and
keeps the causal local window. Within each rejected node split time
into eight groups as usual. For each group of n tokens and each head,

1. Compute its mean key. Pick the token with the largest Euclidean
   distance from it, breaking ties by first occurrence.
2. Store that token's original key **and its paired value** with
   count one. Average the other n−1 pairs with count n−1.
3. Give both entries their normal scaled query scores plus log count.
   No position votes twice. Selection uses no markers, characters,
   answer labels or future observations.

Value chooses the largest value deviation instead. Random uses a
fixed random location. Time16 uses two consecutive half-group
means. These alternatives have the same number of padded slots as
Key. Time8 is the original single mean per subgroup. The exact
hierarchy and its leaf storage are retained. The prototype forms
the groups across scales and spends extra work on these distances.

## Results

Slashes separate the original and additional F185 probes. Each
group tests both questions about two records and swaps both labels.
The fourth metric counts how often the requested digit itself is
present as an exact entry at the final position across heads and
layers. AllFinal is a diagnostic replacing only the last query in
all layers by exact attention over the corresponding sparse prefix.

| Start | Method | Correct / 384 | Complete / 96 | Exact digit % | AllFinal complete / 96 |
|---|---|---:|---:|---:|---:|
| 1461 | Time8 | 124 / 110 | 1 / 1 | 4.5 / 4.0 | 96 / 96 |
| | Time16 | 135 / 126 | 1 / 2 | 4.5 / 3.9 | 96 / 96 |
| | Random | 152 / 134 | 6 / 3 | 9.9 / 8.9 | 96 / 96 |
| | **Key** | **366 / 370** | **81 / 84** | 51.7 / 52.4 | 96 / 96 |
| | Value | 336 / 339 | 64 / 61 | 53.7 / 52.8 | 96 / 96 |
| 1462 | Time8 | 148 / 148 | 8 / 6 | 1.6 / 1.6 | 71 / 71 |
| | Time16 | 157 / 163 | 9 / 8 | 1.8 / 1.8 | 70 / 68 |
| | Random | 202 / 198 | 17 / 11 | 7.2 / 7.0 | 76 / 76 |
| | **Key** | **384 / 384** | **96 / 96** | 58.4 / 58.4 | 96 / 96 |
| | Value | 342 / 344 | 63 / 64 | 41.9 / 43.5 | 70 / 68 |

Key reached 121/126/119 and 122/124/124 out of 128 in the three
distance bands on 1461, and 128 in every band on 1462. Both
passed 116 per band, 72 groups, and ten groups beyond each matched
control. Value failed. Exact coverage alone does not explain the
difference, since Value opened the digit slightly more often on
1461. Both digits had identical aggregate exposure because the
final letter switches within each pair after addresses are chosen.

## What this establishes

Averaging can bury useful exceptions even when markers and exact
positions are available elsewhere in the tree. The F185 readers
were explicitly trained to answer these synthetic questions. The
digits and capital letters stand out among lowercase filler. Both
probes have been studied before. These results do not establish
ordinary language gains, compression of physical storage, video
performance or speed. Test the original language model next.

[Operator](../dev/attention_exception.py) · [Study](../dev/search_exception.py) · [Tests](../dev/test_search_exception.py) · [Makefile](Makefile).
With F157, F185 and F186 archives run `make test preflight`, review
admission, then `make run verify`. Independent FP64 reads matched
within 0.0000016. The maximum count-weighted component error was
below 0.000018. Equal keys matched within 0.00000048. No suffix
edit changed earlier states. The original controls reproduced
F186. Every logit and exact-hit array was reproduced, then totals
were independently checked. Four unit tests and the topic suite
passed. FP32 on the 4090. No training or closed exam.
