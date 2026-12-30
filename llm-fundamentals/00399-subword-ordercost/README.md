# F399 · Choosing the final piece accounts for most of the prediction gain

**Both tests passed.** [Plan](../tasks/00387-subword-ordercost.md) · [Checks](../tasks/00387-subword-ordercost.json)
· [Scoring](../dev/subword_ordercost.py) · [Comparisons](../dev/ordercost_probe.py)
· [Tests](../dev/test_subword_ordercost.py) · [CPU audit](../dev/audit399.py)
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00399/001_ordercost/verified.json)

Putting eight pieces into [F390](../00390-subword-reassemble/README.md)'s
predicted order reduced the cost of the next 32 subwords from **3.4651
to 3.0398 bits per subword**. That recovers 39.53% of the improvement
from restoring the original text. Moving only the predicted final
piece to the end, leaving the other seven shuffled, got **93.84%**
of the predicted order's gain. Sorting those seven helped a little more.

If the true final piece is available, giving the reader just those
16 subwords already beats the entire predicted sequence by **0.10606**
bits [0.08286, 0.13006]. Preserve reliable recency information.

## The same text in different orders

Use the 3,840 open [F386](../00386-subword-confirm/README.md) stories
from F390. Take eight touching pieces of 16 subwords spanning positions
80 through 207, counting from zero. Use only the stored Touch choices.
The tree saw neither positions nor continuation targets. The frozen
[F258](../00258-subword-dense/README.md) reader gets the original
subwords in the selected order, with no separators or extra hints.
Price positions 208 through 239 one at a time, revealing earlier true
targets. A lower score means better prediction.

**Child** uses F373's short-fragment specialist. **Low** uses the child
forecasts of the model trained at two levels. **Together** adds its
forecasts between candidate parents. **Last** puts the chosen piece
last and preserves the other seven in their presented order.
**Only** gives the reader just that chosen piece. **Latest** does
the same with the known final piece.

| Reader input | All 32 | First | Next 7 | Last 24 |
|---|---:|---:|---:|---:|
| Shuffle · presentation order | 3.4651 | 16.0260 | 4.4768 | 2.6467 |
| True · all eight in source order | 2.3892 | 2.5095 | 2.3875 | 2.3847 |
| TrueLast | 2.4936 | 2.7472 | 2.5713 | 2.4604 |
| Latest | 2.9338 | 3.3041 | 3.1351 | 2.8596 |
| Child | 3.0398 | 10.1732 | 3.6995 | 2.5502 |
| ChildLast | 3.0660 | 10.1488 | 3.7269 | 2.5781 |
| ChildOnly | 3.5000 | 10.3534 | 4.2677 | 2.9905 |
| Low | 3.1201 | 11.1200 | 3.8645 | 2.5697 |
| LowLast | 3.1379 | 11.0401 | 3.8726 | 2.5943 |
| LowOnly | 3.5801 | 11.1748 | 4.4335 | 3.0148 |
| Together | 3.1525 | 11.5692 | 3.9282 | 2.5755 |
| TogetherLast | 3.1647 | 11.4734 | 3.9251 | 2.5967 |
| TogetherOnly | 3.6049 | 11.5448 | 4.4741 | 3.0205 |

The very first subword accounts for **43.01%** of Child's savings
over Shuffle. After the reader sees eight true targets, Child is
cheaper than Latest over the final 24. Even unordered older context
helps. Adding the seven shuffled pieces before Child's final choice
saves 0.43400 [0.42309, 0.44516] compared with ChildOnly.

## Moving one piece and then sorting the rest

These are reductions in bits per target, with paired 95% intervals.
The two steps sum to the full saving against Shuffle. All three
prefixes in each comparison contain the same 128 subwords.

| Order | Move the final piece | Then order the other seven | Total |
|---|---:|---:|---:|
| True | 0.97151 [0.95230, 0.98963] | 0.10436 [0.09958, 0.10922] | 1.07587 |
| Child | 0.39910 [0.37378, 0.42352] | 0.02618 [0.01954, 0.03254] | 0.42528 |
| Low | 0.32725 [0.30191, 0.35077] | 0.01775 [0.01110, 0.02427] | 0.34500 |
| Together | 0.30041 [0.27629, 0.32425] | 0.01222 [0.00554, 0.01890] | 0.31263 |

Child saved 0.42528 [0.39776, 0.45172] against Shuffle, above 0.010.
Its savings exceeded one quarter of True's by 0.15632 [0.13180, 0.17994].
The second step cleared its separate 0.003 target and a positive lower
bound. The 93.84% share depends on applying these two interventions in
this order. Child cost 0.54622 [0.52513, 0.56772] more than TrueLast.

Low and Together recovered 32.07% and 29.06% of True's savings.
Relative to Child they cost an extra 0.08028 [0.06245, 0.09870]
and 0.11266 [0.09163, 0.13355]. Combining the levels in Together
cost 0.03237 [0.01398, 0.05074] more than Low.

## Which stories benefited?

A positive saving is a reduction versus Shuffle. Each row splits
the same 3,840 stories in two different ways. The groups depend on
the predictions themselves. They can differ in difficulty.

| Order | Final correct | Saving | Final wrong | Saving | Whole order correct | Saving | Other orders | Saving |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Child | 1,659 | 1.0766 | 2,181 | −0.0702 | 881 | 1.1169 | 2,959 | 0.2194 |
| Low | 1,426 | 1.0723 | 2,414 | −0.0846 | 583 | 1.1236 | 3,257 | 0.2056 |
| Together | 1,352 | 1.0680 | 2,488 | −0.0978 | 546 | 1.1303 | 3,294 | 0.1771 |

Child ended correctly on 43.20% of stories and placed all eight
correctly on 22.94%. When its last choice was right, sorting the
other seven saved a further 0.0798 bits. When wrong, it cost 0.0146
more. None of the planned groups fell below the 100-story floor.

## Scope and verification

Order selection used F390's exhaustive search over 40,320 permutations
and assumes access to the original text. There is no evidence here of
faster inference or smaller storage. A reliable timestamp may be worth
more than inferring the order. This tests one reader on reused open
stories with touching pieces. The true continuation soon supplies its
own context. Free generation and gaps remain untested.

Use source `6d3fcf9c`, a 4090 and the [Makefile](Makefile) with F257,
F258, F386 and F390 archives. Five tests passed. Qualification checked
all 30,720 pieces and 11,520 model orders, reproduced 32 pairs of
archived F386 costs and tested first-target causality. On 256 separate
pilot stories True saved 1.06726 bits over Shuffle, above 0.02.
All 13 prefixes were bound before scoring. Reader weights stayed fixed.
Scoring took 7.72 seconds in total excluding setup, saving and analysis.
Peak reserved GPU memory was 394,264,576 bytes.

Replay matched every saved array. The independent CPU audit reconstructed
all prefixes, checked 1,597,440 target costs from saved normalizers and
target logits and recalculated full distributions for two stories per
condition. It verified both decisions and 5,000 paired story resamples
with seed 3991. A separate equality check found identical costs for all
881 Child orders matching True and all 1,659 ChildLast orders matching
TrueLast. No fitting or closed data.

```sh
export OUT=$(mktemp -d)
make test preflight
# Check setup.json and record admission before scoring.
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
