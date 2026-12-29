# F205 · Can eight regions share eight exception slots?

**Negative for both policies on text** · [Plan](../tasks/00193-exception-budget.md)
· [Index](../dev/exception_budget.py) · [Pairs](../dev/exception_budget_pairs.py)
· [Replay](../dev/exception_budget_study.py) · [Audit](../dev/exception_budget_verify.py)
· Code `7c4acc30` · `exp/00205`
· [Scores](/home/user/data/research/llm-fundamentals/exp_00205/001_budget/verified.json)

All 64 controlled pairs survived distracting outliers when queries
selected the slots. A fixed slot per group lost every clustered pair.
On text the gain over fixed allocation was under 0.5% on both
starts and chronological means were stronger. The candidate bank
had often discarded the relevant key before allocation.

## Matched comparison

Reuse the F203 causal stream of 64 packets, newest two exact,
and 16 votes per older binary root. Time16 uses chronological
means. Immediate uses one exceptional key and the remaining mean
in each of eight regions. Expand the stored candidate set to two
per region and carry only two winners per region at each merge.
Keep eight means for the unselected mass. Allocate the remaining
eight votes by distance to the mean when building the index (Key)
or by dot product at query time (Query). Fixed takes one per region.
Pool lets the top eight win globally. Random assigns quotas at random.
Shuffle permutes the quotas from Pool. Both controls still select
the top candidates inside their assigned regions.

## Results

The first three columns count successful controlled pairs out of
64. Each query must retrieve two signed values together and again
after their signs flip. When clustered, both signals occupy the
same region. Distractors introduce larger unrelated keys elsewhere.
The final two columns give late relative RMS head error against
dense attention on the shared 8K report passage, 528 reads per
start. Lower is better. All four layers and every head contribute.

| Arm | Clustered | Spread | Distractors | 1461 | 1462 |
|---|---:|---:|---:|---:|---:|
| Dense | 64 | 64 | 64 | 0 | 0 |
| Time16 | 0 | 0 | 0 | 0.20632 | 0.21617 |
| Immediate | 0 | 64 | 0 | 0.21406 | 0.2205 |
| KeyFixed | 0 | 64 | 0 | 0.21385 | 0.22003 |
| KeyRandom | 18 | 33 | 18 | 0.21404 | 0.22164 |
| KeyShuffle | 32 | 64 | 32 | 0.21419 | 0.22161 |
| KeyPool | 64 | 64 | 0 | 0.21356 | 0.22015 |
| QueryFixed | 0 | 64 | 0 | 0.21259 | 0.21878 |
| QueryRandom | 18 | 33 | 18 | 0.2136 | 0.22129 |
| QueryShuffle | 26 | 46 | 33 | 0.21393 | 0.22118 |
| QueryPool | 64 | 64 | 64 | 0.21215 | 0.2177 |

For QueryPool the relative gains over QueryFixed were 0.21% and
0.49%, below 2%. KeyPool very slightly hurt the second start.
Both missed the no-regression condition against Time16. This is
a case where a useful capability on constructed inputs hardly
changed the error on ordinary reading.

## What can the selector still reach?

Consider the 132 queries with the heaviest single old attention
peak on each start. Below, bank counts that key surviving selection
into the index. Direct counts it reaching a final explicit vote.
The peak ranking uses dense attention only in the external scorer.
A peak is not a semantic fact.

For 1461 minimum, median and maximum probability were 0.00616, 0.00901, 0.05980.
For 1462 minimum, median and maximum probability were 0.00656, 0.00995, 0.07392.

| Policy | Bank | Direct | Peak RMS | Late RMS by layer | Validation late RMS |
|---|---:|---:|---:|---|---:|
| 1461 Time16 | 0 | 0 | 0.2908 | 0.288 / 0.132 / 0.202 / 0.236 | 0.2169 |
| 1461 Immediate | 22 | 22 | 0.296 | 0.266 / 0.139 / 0.214 / 0.245 | 0.2203 |
| 1461 KeyFixed | 41 | 22 | 0.296 | 0.266 / 0.139 / 0.214 / 0.245 | 0.2202 |
| 1461 KeyRandom | 41 | 22 | 0.2963 | 0.264 / 0.139 / 0.214 / 0.245 | 0.2204 |
| 1461 KeyShuffle | 41 | 18 | 0.2961 | 0.267 / 0.140 / 0.214 / 0.245 | 0.2202 |
| 1461 KeyPool | 41 | 24 | 0.2953 | 0.263 / 0.140 / 0.214 / 0.244 | 0.22 |
| 1461 QueryFixed | 41 | 41 | 0.2946 | 0.254 / 0.140 / 0.213 / 0.243 | 0.2166 |
| 1461 QueryRandom | 41 | 32 | 0.2955 | 0.261 / 0.140 / 0.214 / 0.244 | 0.2179 |
| 1461 QueryShuffle | 41 | 32 | 0.2964 | 0.261 / 0.139 / 0.214 / 0.245 | 0.2209 |
| 1461 QueryPool | 41 | 41 | 0.2944 | 0.249 / 0.142 / 0.212 / 0.243 | 0.2162 |
| 1462 Time16 | 0 | 0 | 0.314 | 0.237 / 0.148 / 0.215 / 0.250 | 0.225 |
| 1462 Immediate | 44 | 44 | 0.305 | 0.230 / 0.144 / 0.220 / 0.258 | 0.2221 |
| 1462 KeyFixed | 67 | 45 | 0.3034 | 0.230 / 0.144 / 0.221 / 0.257 | 0.2208 |
| 1462 KeyRandom | 67 | 39 | 0.3097 | 0.229 / 0.144 / 0.224 / 0.258 | 0.2255 |
| 1462 KeyShuffle | 67 | 40 | 0.3096 | 0.229 / 0.145 / 0.224 / 0.257 | 0.221 |
| 1462 KeyPool | 67 | 52 | 0.3043 | 0.233 / 0.144 / 0.219 / 0.258 | 0.2203 |
| 1462 QueryFixed | 67 | 67 | 0.3014 | 0.220 / 0.143 / 0.219 / 0.257 | 0.2155 |
| 1462 QueryRandom | 67 | 52 | 0.3098 | 0.224 / 0.143 / 0.223 / 0.259 | 0.2232 |
| 1462 QueryShuffle | 67 | 41 | 0.3087 | 0.223 / 0.145 / 0.224 / 0.257 | 0.2197 |
| 1462 QueryPool | 67 | 67 | 0.2991 | 0.219 / 0.142 / 0.217 / 0.256 | 0.2146 |

QueryFixed already used every surviving peak, 41 and 67 from
132 in the larger bank. No redistribution could recover the other
91 or 65. Test the importance of the index by increasing the
candidate budget while holding the final votes constant.

## Costs and checks

All methods used 19,232 votes per head over 64 queries. Query
added 2,976 candidate logits of which 1,488 were reused and 1,488
discarded. Per-head arithmetic and peak numerical bytes are shown
below. Times are median microseconds for one packet or one query
on a single NumPy thread for report 1461, including counters.
Other experiments were active. See the archive for address traffic,
rejected candidates, sorting comparisons and timing by start.

| Policy | Modeled operations | Peak bytes | Build µs | Read µs |
|---|---:|---:|---:|---:|
| Time16 | 6258411 | 444928 | 49.0 | 103.5 |
| Immediate | 8020619 | 487616 | 159.7 | 137.0 |
| KeyFixed | 8194811 | 545984 | 184.5 | 136.7 |
| KeyRandom | 8194811 | 545984 | 249.9 | 139.0 |
| KeyShuffle | 8194811 | 545984 | 234.1 | 138.8 |
| KeyPool | 8194811 | 545984 | 190.0 | 136.5 |
| QueryFixed | 8766203 | 512704 | 131.9 | 310.7 |
| QueryRandom | 8766203 | 512704 | 134.6 | 446.0 |
| QueryShuffle | 8766203 | 512704 | 134.1 | 463.4 |
| QueryPool | 8766203 | 512704 | 130.8 | 326.5 |

Eleven tests and the shared suite passed. Independent reconstruction
from the sources checked every choice and reported output, accounting
and synthetic pair. Late means packet 32 through 64. All passages
are reused diagnostics with frozen dense inputs. No generalization,
training-speed or language performance claim. The index and queries
are linear and logarithmic respectively at fixed width. Reproduce
on CPU with the F178 archive and check admission before scoring.

```sh
work=$(mktemp -d)
make OUT="$work" test preflight
make OUT="$work" run verify
```
