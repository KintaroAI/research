# F485 · One head learned to search and changed earlier behavior

**Address learning passed. Practical recovery and 16K transfer failed.**
[Plan](../tasks/00473-recsa-onehead.md) · [Checks](../tasks/00473-recsa-onehead.json)
· [Mask](../dev/recsa_lock.py) · [Runner](../dev/recsa_onehead.py)
· [Tests](../dev/test_recsa_onehead.py) · [Independent audit](../dev/audit485.py)
· Source `cb80a44c` · Tag `exp/00485`
· [Data](/home/user/data/research/llm-fundamentals/exp_00485/001_onehead/verified.json)

The first head of the last layer learned to open the earlier
mention on **165 of 256** interrupted 4K edits. The shifted-label
control got 41. Updating only the query and key projections of
this head changed access to older information. This still lost
**38 of 69** intact 4K wins by count relative to the starting reader.
Protecting most weights does not by itself guarantee that the
model will keep using the same evidence.

## Exactly what changed

Start from F435 LearnedLong. Keep the F461 stream, rate, 32,768
updates per arm, repeated-name loss, auxiliary supervision at
three scales and .02 coefficient. Offset flips bit six of each
training address. Both arms use the normal tree at evaluation
with no supplied address. A gradient hook permits only QKV rows
0–63 and 256–319 in layer four. Use fresh AdamW, no weight
decay, and clip the remaining gradient norm at one. Exactly
**32,768 of 6,764,544 Transformer parameters** changed in each
arm, 0.4844%. The separate fixed poolers are excluded. Protected
entries of the optimizer moments stayed zero.

## Results

| Reader | Original /512 | Intact 4K | Gap 4K | Intact 16K | Gap 16K | 4K bits |
|---|---:|---:|---:|---:|---:|---:|
| Start | 341 | 69 | 1 | 63 | 1 | 2.11559 |
| Intact practice | 331 | 65 | 0 | 62 | 0 | 2.13342 |
| Plain | 274 | 28 | 7 | 19 | 0 | 2.16729 |
| One-head Offset | 97 | 13 | 12 | 12 | 2 | 2.19743 |
| One-head Address | 262 | 31 | 27 | 16 | 8 | 2.18060 |
| Whole-model Address | 271 | 44 | 34 | 16 | 7 | 2.20052 |

Each long condition counts stories out of 128 whose two name
edits both passed. Intact places extra text before both mentions.
Gap puts it between them. Whole-model Address comes from
[F461](../00461-recsa-address/README.md). Plain trained the
whole reader without the auxiliary location task in
[F446](../00446-recsa-resume/README.md). The closest comparison
here is Address versus Offset.

4K interrupted wins rose by 15 [6, 24] over Offset and 20
[11, 29] over Plain. The supervised head opened 165 individual
targets versus 41 and 43 respectively. This met the mechanism
test. The reader missed 32 interrupted pairs, 90% retention
and the ordinary cost bound. At 16K the head opened 134 of
256 targets while only eight pairs passed. Finding a group
and using its information are different requirements. Paired
intervals resample stories 5,000 times. One seed, reused open
probes, explicit training addresses and a particularly weak
shifted-label control limit the conclusion.

## Checks and replay

One preliminary check expected bitwise-equal gradients in two
separate GPU backward passes. Four entries differed by at most
3.052e−5. Atomic reductions can round differently. Before
training, we verified exact agreement before and after masking
on the same backward computation. The relative norm differences
between passes were 9.26e−5 and 2.09e−5, both cosines 1.0.
No protected entry moved.

Run `make test preflight run verify CACHE=/path/to/cache OUT=/fresh/directory`
with F146 and the listed archives. Fresh replay checked saved
validations and terminal predictions. The CPU audit independently
counted changes at all five checkpoints and verified labels,
scores and decisions. Both development suites passed.
