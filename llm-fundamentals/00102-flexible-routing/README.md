# F00102 · When should both branches compete?

**Complete · 27 December 2026** · Source `exp/00102` (`4eac0a48`) · [Plan](../tasks/00090-flexible-routing.md) · [Router](../dev/flexible_routing.py) · [Scorer](../dev/flexible_score.py) · [Reproduce](Makefile)

**A small table can usually choose two children and invite the other two on
close decisions.** On 2,048 fresh tests per order, opening both branches about
26% of the time used **37% fewer Transformer prefix forecasts**. Average loss
changed by +0.00127 and −0.00104 bits per character against always asking all
four. Both original skills stayed within the 0.03 retention limit. The measured
batch time fell by 17.4% on the RTX 3090 and 20.0% on the RTX 4090.

[Explore prediction quality, cost and timing](/home/user/data/research/llm-fundamentals/exp_00102/comparison.html) · [All scores](/home/user/data/research/llm-fundamentals/exp_00102/summary.json)

## What changes when a choice is close?

In [F101](../00101-frozen-tree/README.md), two specialist parents each produced
two children. S learned Shakespeare and G learned GPT-4 TinyStories. The children
specialized in ordinary spelling or text with **i** and **o** exchanged. The
frozen parents sometimes sent a passage down the wrong branch, hiding a better
child. Run both children on the preferred branch. When the selector's two losses
are close, let all four compete. The smallest loss on the first 32 observed
targets wins. Score the winner on the following 96, with the true preceding
characters. All Transformers stay frozen.

The table replaces both parent Transformers during inference. It learns their
choices from prefixes of earlier training passages. Each branch has a table of
character transitions. For example, it can favor a branch where a particular letter
is more probable after the two characters just seen. The absolute difference
between the tables' average losses measures confidence. No source or spelling
labels are given to the selector.

## Prediction quality and cost

Each column pair shows one F64 pretraining order. SG learned Shakespeare first,
GS learned stories first. Lower loss is better. Cost counts Transformer candidates
on the prefix. Table 25 and 50 use the corresponding percentile of gaps on
calibration passages. Full uses the original parent Transformers as detectors.

| Policy | SG cost | SG loss | GS cost | GS loss |
|---|---:|---:|---:|---:|
| Table, always two children | 2.000 | 2.40811 | 2.000 | 2.35552 |
| **Table 25** | **2.517** | **2.39277** | **2.522** | **2.34154** |
| Table 50 | 3.009 | 2.39063 | 3.018 | 2.34193 |
| Full, always two children | 4.000 | 2.40525 | 4.000 | 2.35815 |
| Full 25 | 4.502 | 2.39293 | 4.477 | 2.34626 |
| Full 50 | 5.023 | 2.39102 | 5.014 | 2.34248 |
| Free, all four Tree children | 4.000 | 2.39150 | 4.000 | 2.34258 |
| Flat, four trained in direct competition | 4.000 | 2.38785 | 4.000 | 2.34182 |
| Frozen, original parents alone | 2.000 | 2.83612 | 2.000 | 2.81735 |

**Both table thresholds qualified.** The [predeclared choice](../tasks/00090-flexible-routing.md)
was the cheaper one passing in both orders. Each must beat always choosing a
pair and the expected loss of random openings at equal cost, change at least one
decision and use at most 3.2 candidates on new passages. Mean new loss may exceed
neither Free nor Flat by over 0.03. Each old skill must stay within 0.03 of both
Free and Frozen. Table 25 cost 0.00492 more than Flat in SG and saved 0.00028 in GS.
The full parent rules recovered quality but used more forecasts than Free.

## Did uncertainty predict when to spend extra work?

The random control gives each new passage the same probability of receiving
the second pair. Its exact expected loss is the weighted mean of the two-child
and Free losses, weighted by the fractions closed and open. The same calculation
is recorded separately for each old skill at its observed count. The control
does not use test outcomes to decide where to open.

| Order and policy | Opened / 2,048 | Changed winner | Helped | Hurt | Random loss | Savings vs random |
|---|---:|---:|---:|---:|---:|---:|
| SG Table 25 | 529 | 174 | 115 | 59 | 2.40382 | 0.01105 |
| GS Table 25 | 535 | 163 | 117 | 46 | 2.35214 | 0.01060 |
| SG Table 50 | 1,033 | 211 | 139 | 72 | 2.39973 | 0.00910 |
| GS Table 50 | 1,042 | 204 | 138 | 66 | 2.34894 | 0.00701 |
| SG Full 25 | 514 | 131 | 89 | 42 | 2.40180 | 0.00887 |
| GS Full 25 | 488 | 122 | 88 | 34 | 2.35444 | 0.00818 |
| SG Full 50 | 1,048 | 159 | 107 | 52 | 2.39821 | 0.00719 |
| GS Full 50 | 1,038 | 154 | 111 | 43 | 2.35026 | 0.00778 |

Table 25 opened on 163 of 228 and 169 of 221 mistaken source choices. A source
mistake need not be a forecast mistake. Opening helped the continuation on 232
of the 337 changed decisions across these related runs. It hurt 105. The prefix
winner can lose on the next 96 characters. That also explains how a restricted
competition can sometimes do slightly better than Free.

Exploratory 95% bootstrap intervals for Table 25 minus Free were −0.00279 to
+0.00537 in SG and −0.00470 to +0.00246 in GS. Resample 512 base windows per
source 4,000 times with seed 2926, keeping both spellings together. Both intervals
include zero. They describe passage variation conditional on these checkpoints.

## Which skills paid a price?

Absolute loss on new conditions and signed changes from Frozen on original
F64 end probes. Positive changes mean worse predictions.

| Order and policy | S | S i↔o | G | G i↔o | Old S change | Old G change |
|---|---:|---:|---:|---:|---:|---:|
| SG Table 25 | 2.61923 | 2.70802 | 2.04920 | 2.19461 | −0.03822 | +0.02154 |
| SG Table 50 | 2.61614 | 2.70903 | 2.04757 | 2.18978 | −0.02705 | +0.00912 |
| SG Free | 2.61919 | 2.71293 | 2.04839 | 2.18549 | −0.02331 | +0.00912 |
| GS Table 25 | 2.57498 | 2.67560 | 2.03103 | 2.08456 | −0.03630 | −0.01020 |
| GS Table 50 | 2.57141 | 2.68007 | 2.03339 | 2.08285 | −0.03812 | −0.01017 |
| GS Free | 2.57380 | 2.67912 | 2.03545 | 2.08195 | −0.03812 | −0.01017 |

The tightest limit was SG old stories. Table 25 increased loss by 0.02154 over
Frozen and 0.01242 over Free. Always keeping the table's first choice cost 0.03970
over Frozen here, outside the limit. The extra checks mattered for retention.
These are changes in access to fixed weights. Forgetting during learning remains open.

## What did the savings buy?

Each timing includes the selector, grouping, selected prefix forecasts and
the winning child's second pass on all 128 targets, including recomputation
of the prefix. The batch contains 2,048 new and 512 old examples. Report the
median of nine synchronized runs after one warmup, rotating policy order.
Inputs and models are resident and each call has at most 256 rows.

| GPU and order | Policy | Prefix candidates | All targets scored | Batch time | Time saved vs Free |
|---|---|---:|---:|---:|---:|
| RTX 3090 SG | Free | 10,240 | 655,360 | 228.87 ms | — |
| RTX 3090 SG | Table 25 | 6,414 | 532,928 | 189.14 ms | 17.4% |
| RTX 3090 SG | Table 50 | 7,708 | 574,336 | 203.86 ms | 10.9% |
| RTX 4090 GS | Free | 10,240 | 655,360 | 193.67 ms | — |
| RTX 4090 GS | Table 25 | 6,426 | 533,312 | 154.95 ms | 20.0% |
| RTX 4090 GS | Table 50 | 7,688 | 573,696 | 168.93 ms | 12.8% |

The two lookup tables combined occupy 326,592 bytes in float64, plus a symbol
index and thresholds. Four resident children need 8,994,816 weight bytes. Free
uses only those weights. Full adds 4,497,408 parent weight bytes. The offline
audit separately ran ten predictors on 2,560 × 128 targets per order, or
3,276,800 scores. Other policies were reconstructed from these losses. Their
candidate counts describe the rule and no speedup is claimed for them. Batched
teacher-forced timings cannot establish single-stream latency or training savings.

## Calibration and fresh passages

Use F101 seed 2701, final Tree and Flat after 4,096 updates, plus the [F64](../00064-local-split/README.md)
originals. For each order use the first 3,072 F101 training prefixes, one
initial character and 32 observed transitions each. Group by the lower-loss
parent recorded on that prefix. Only the prefix transitions contribute counts.
Add half a count per possible next symbol after one letter. After two letters,
add eight counts in proportion to the one-letter probabilities. Use the first
table for the first transition and the second for the remaining 31.

Reserve the last 1,024 F101 training prefixes to measure absolute loss gaps.
Open both pairs when the gap is at or below the cutoff. First index wins exact
ties among candidates. Cutoffs in bits per character, with linear interpolation.

| Order | Table 25 | Table 50 | Full 25 | Full 50 |
|---|---:|---:|---:|---:|
| SG | 0.21797 | 0.41450 | 0.22801 | 0.45331 |
| GS | 0.22096 | 0.41501 | 0.22591 | 0.43657 |

The [fresh sample](../dev/flexible_text.py) uses seed 2925. Draw 512 windows
from F101's Gutenberg Shakespeare grid, rejecting 163 that share 48-character
runs with earlier material or selected windows. Take 512 distinct GPT-4 story
records from data03 rows 55,000–55,942. Check 128-character matches against
both generations. Test ordinary and i/o spellings on the same base excerpts.
Seven pairs have identical openings. The two unchanged F64 end probes contain
256 passages each. Both orders share all passages and one initialization.
The closed exam stayed sealed.

## Verification and reproduction

From this directory with the topic environment, F64 and F101 archives, data03
and data00, choose a fresh output directory.

```sh
export OUT=/tmp/f102-fresh
make test
make -j2 run
make score verify page
```

[Plan](../tasks/00090-flexible-routing.md) committed at `c12f77fa`, inference at
`ecb8158d`. We used checked local copies `SOURCE=/tmp/f101 BASE=/tmp/f96seed`.
The [independent CPU check](../dev/verify_flexible.py) reconstructed all table
entries and thresholds, checked weights against F101, replayed choices, control
expectations and decisions, checked sample forecasts and reproduced the F101
old probe losses exactly. All 15,360 actual policy routes matched the audit.
The largest individual suffix mean difference was below 0.00000062 bits
per character. An independent rerun of the same procedure matched data, raw
losses, routes and decisions exactly. Wall times varied. The five [tests](../dev/test_flexible_routing.py)
and topic CUDA suites passed. All eight selections of the [offline viewer](../dev/flexible_page.py)
passed browser checks at five widths from 320 to 1,280 pixels.

## Next

Use Table 25 as the frozen routing baseline. Compare it with Free on a fresh
interleaved training stream from identical F101 Tree checkpoints. Let only
the winner update. Evaluate each set of weights with both routing rules. This
separates a temporary access error from lasting damage caused by sending
updates to the wrong specialist. Keep [pruning and sharing](../../BRANCHING.md#when-can-we-remove-or-share-a-predictor)
as separate tests.
