# F208 · Which skipped interval deserves more detail?

**Passed on both starts** · [Plan](../tasks/00196-attention-menu.md)
· [Reader](../dev/attention_menu.py) · [Independent audit](../dev/audit208.py)
· [Tests](../dev/test_attention_menu.py) · Code `0014b617` · `exp/00208`
· [Verified data](/home/user/data/research/llm-fundamentals/exp_00208/001_menu/verified.json)

Redistributing time groups within each query cut aggregate head
output error **3.52% and 3.38%** versus eight groups per interval
at the same charged cost. A rule using only interval width after
the common search already cut error 2.90% and 2.80%. The richer
choice missed the separate 1% threshold against both simpler
controls. The evidence supports flexible placement. The value of
combining width with the key score remains uncertain.

## Where the groups go

[F206](../00206-attention-credit/README.md) shifted work between
queries and lost to a steady allowance. Here each query keeps
the full allowance. Reuse the [F178](../00178-attention-replay/README.md)
frozen Dense queries, keys and values from starts 1461 and 1462.
Each start uses the same two 8,192-byte passages, one for choosing
rules and one for reporting. In each of 16 heads, read 128 positions
beginning at each of 4096, 5376, 6656 and 8064. That gives 8,192
head queries per passage and start.

Keep the same four-way beam search, four exact 32-position leaves
and 129–256 local positions including the current one. The search
leaves C older intervals unopened, 21–25 here. Time8 divides each
into eight equal consecutive groups. A flexible rule gives each
interval 2, 4, 8, 16 or 32 groups, always totaling 8C. Each group
uses its mean key and value. Multiply its exponential weight by
the number of positions it represents. Normalize once across all
groups and exact positions.

For an interval of width w let d = log₂(w/32) and k = floor(4s),
where s is its scaled mean-key score from the beam. The five
priorities Long, Short, Key, Blend and Mass use d, −d, k, k+d and
k+3d respectively. Equal scores favor wider intervals, then earlier
ones. Each pattern promotes the first m intervals and demotes the
last few. The rest keep eight groups. For example, with C = 25,
Sharp gives five intervals 32 groups each and the other 20 just
two apiece, preserving the original 200 groups.

| Pattern | m | Groups per promotion | Demotions | Groups per demotion |
|---|---:|---:|---:|---:|
| Mild | floor(C/8) | 16 | 2m | 4 |
| Tilt | floor(C/4) | 16 | 2m | 4 |
| Wide | floor(C/7) | 32 | 6m | 4 |
| Sharp | floor(C/5) | 32 | 4m | 2 |

**Tuned** picks one rule per head by minimum summed squared output
error on validation, across the 20 combinations and Time8. Freeze
it before scoring the report passage. **Static** restricts the
choice to Long, Short and uniform. **Shallow** allows Key and
uniform. **MassTilt** uses a fixed rule without calibration.
**Random** shuffles Tuned's group counts per query. **Reverse**
inverts its priority order. Both preserve the counts exactly.

## Report errors

Entries give 1461 / 1462. Relative RMS divides the combined error
norm by the combined norm of the dense outputs.
The hard subset takes the 13 largest squared errors from F206's
four-group reader in each head and window, 832 rows. Ordinary covers
the remaining 7,360. TV averages half the absolute probability
difference summed over positions. P95 measures individual relative
output errors. Uniform counts queries leaving every interval at
eight groups, out of 8,192.

| Rule | Relative RMS | Hard | Ordinary | TV | P95 | Uniform |
|---|---:|---:|---:|---:|---:|---:|
| Time8 | 0.150766 / 0.151531 | 0.190322 / 0.195919 | 0.144028 / 0.144168 | 0.133851 / 0.144796 | 0.603824 / 1.345830 | 8,192 / 8,192 |
| Tuned | 0.145465 / 0.146406 | 0.183633 / 0.189670 | 0.138963 / 0.139219 | 0.131709 / 0.142686 | 0.564648 / 1.256253 | 0 / 0 |
| Static | 0.146389 / 0.147294 | 0.185924 / 0.192167 | 0.139626 / 0.139803 | 0.131934 / 0.142843 | 0.576993 / 1.256253 | 1,536 / 0 |
| Shallow | 0.146786 / 0.147390 | 0.185565 / 0.191266 | 0.140173 / 0.140094 | 0.132992 / 0.143336 | 0.564648 / 1.275945 | 1,536 / 1,536 |
| MassTilt | 0.149836 / 0.151137 | 0.188892 / 0.195083 | 0.143188 / 0.143856 | 0.132765 / 0.143912 | 0.605265 / 1.359594 | 0 / 0 |
| Random | 0.151293 / 0.152778 | 0.192027 / 0.198381 | 0.144328 / 0.145190 | 0.136924 / 0.148325 | 0.595034 / 1.329005 | 0 / 0 |
| Reverse | 0.155512 / 0.156504 | 0.197421 / 0.203349 | 0.148346 / 0.148706 | 0.138703 / 0.149869 | 0.621236 / 1.379121 | 0 / 0 |
| ProfileOracle | 0.141605 / 0.142531 | 0.176780 / 0.183518 | 0.135657 / 0.135751 | 0.131287 / 0.141392 | 0.560738 / 1.256253 | 101 / 115 |
| SwapOracle | 0.147019 / 0.147900 | 0.184804 / 0.191015 | 0.140601 / 0.140753 | 0.132828 / 0.143975 | 0.590300 / 1.333233 | 0 / 0 |
| UnionOracle | 0.141298 / 0.142134 | 0.176527 / 0.183003 | 0.135339 / 0.135374 | 0.131079 / 0.141220 | 0.560559 / 1.256253 | 0 / 0 |

Tuned needed a 2% cut overall against both Time8 and Random, a
2% cut on hard rows against Time8, at most a 1% ordinary increase
versus Time8 and identical charged work on every row. One passing
start would be inconclusive and zero negative. Both passed. Tuned
cut error against Random by 3.85% / 4.17%. Against Time8,
hard errors fell 3.51% / 3.19% and ordinary errors fell 3.52% / 3.43%.

The separate attribution test required a 1% overall advantage over
each restricted choice on both starts. Tuned gained only 0.63% /
0.60% over Static and 0.90% / 0.67% over Shallow. It chose Short
for six and seven heads respectively, all in the first two layers.
Those heads favored *narrower* skipped intervals. The beam had
already used the current query to determine which intervals remained.

## What perfect choices could buy

Only the last three rows use the report target to choose a rule
per query. ProfileOracle picks the best of all 21 profiles. SwapOracle
considers Time8 and every way to give one interval 16 groups and
two others four each. It scores the joint output including the
changed denominator. Even this best single swap trailed Tuned.
UnionOracle takes the better of the two searches on each query.
It lowered error a further 2.86% / 2.92% relative to Tuned.
This measures room inside these menus. Other allocations remain open.

## What the reader pays

A unit represents one 64-wide key dot product or weighted value
contribution. Time8 originally spent 16C units after the common
route and exact reads. For p equal groups the sum of their scaled
scores equals p times the parent score. Subtract the first p−1
scores to recover the last. This saves one dot product per parent.
Allow 64 scalar operations per saved unit for score recovery,
priority and counting buckets. The same shortcut is available to uniform
Time8. Its vector-only lower bound is also 15C.

| Per report start | Count |
|---|---:|
| Beam probes | 376,832 |
| Exact positions, two units each | 2,625,536 |
| Summary key scores computed directly | 1,318,912 |
| Summary value contributions | 1,507,328 |
| Vector units | 8,454,144 |
| Scalar allowance in charged units | 188,416 |
| Total charged units | 8,642,560 |
| Largest single query, charged units | 1,217 |

The planned scalar tally of 32 operations per parent and four per
bucket, with at most 65 + 3 max(d) buckets, fit every row. It totaled
8,626,176 against a cap of 12,058,624. This proxy excludes addressing,
interpreter and library overhead. With fixed width the prefix tree
uses O(n) storage and the reader takes O(n log n) work over n arrivals.
These bounds apply to a single rule on saved states.

The offline evaluator shared all five resolutions across profiles.
Its report bank alone used 10,739,712 key scores and 11,681,792
value contributions per start. SwapOracle considered 44,199,936
legal triples per start. Calibration, dense references, diagnostics
and these searches are outside the single-reader allowance.

## Checks and limits

Six tests, admission, the shared suite, an exact rerun and the separate audit passed.
On 128 admission probes, suffix changes had zero effect. The largest
recovered score discrepancy was below 9.24e−14 and direct answers
agreed within 3.34e−16, against a 1e−10 limit. The synthetic swap
search matched direct enumeration within 9e−16. On every report row
Time8 reproduced the F206 route counts, output and TV within
1e−10. Executing Tuned alone agreed with the shared evaluator to
the same tolerance. The audit checked all profile choices and costs,
then recomputed one validation and one report position per head
and window from the raw keys, including report swap minima.

Both starts reuse previously studied text. The replay leaves later
layers' queries unchanged and measures local head error. Transfer
to a frozen reader, language quality and runtime remain untested.

Use the F178 and F206 archives. Check admission before the second
stage. The run used two workers and one BLAS thread per worker.

```sh
work=$(mktemp -d)
make OUT="$work" CPU=../dev/venv/bin/python WORKERS=2 test preflight
make OUT="$work" CPU=../dev/venv/bin/python WORKERS=2 run verify audit
```
