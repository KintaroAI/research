# F657 · Which decisions benefit from predicting a hidden paragraph?

**Partial evidence.** In the article archives the middle cut accounts
for 32 of the 35 extra hits on average across switching orders. On
open conversation histories that pattern did not hold. Keep the
simpler mean as the conversation reference. The two-dataset criterion
in the [plan](../tasks/00645-e5-stages.md) failed.

## Exchange decisions without retraining

Use the [F625](../00625-e5-latent/README.md) J and S trees. J learned
to predict the true missing center alongside retrieval. S predicted a
different center from the same article. Each made all its own summaries
from its own children before search. The letters in a path select
which scores choose 32 octets, then 16 quartets, then eight pairs.
Rank the surviving original windows, returning up to four addresses.
Swapping a score table preserves the earlier choices. This isolates
a search decision without asking J to interpret hidden states made by S.

The next columns count questions with **all** relevant evidence still
present after each cut. Reads count reachable vector comparisons for
one search policy, including leaf scores. The three 1,024-window
article archives have 8,439 questions on 44 held-out articles.
For open LongMemEval count 170 single-source and 300 multiple-source
cases. Keep the 14 requiring more than four returns. Count work on
all 500 histories including 30 without labels.

### Articles

| Path | Octets | Quartets | Pairs | Complete | Reads |
|---|---:|---:|---:|---:|---:|
| JJJ | 8,265 | 8,165 | 8,048 | 7,948 | 2,025,360 |
| JJS | 8,265 | 8,165 | 8,039 | 7,938 | 2,025,360 |
| JSJ | 8,265 | 8,130 | 8,021 | 7,918 | 2,025,360 |
| JSS | 8,265 | 8,130 | 8,011 | 7,909 | 2,025,360 |
| SJJ | 8,273 | 8,169 | 8,057 | 7,960 | 2,025,360 |
| SJS | 8,273 | 8,169 | 8,044 | 7,946 | 2,025,360 |
| SSJ | 8,273 | 8,133 | 8,026 | 7,923 | 2,025,360 |
| SSS | 8,273 | 8,133 | 8,014 | 7,913 | 2,025,360 |

### Open histories

| Path | Octets | Quartets | Pairs | Complete | Reads | Single | Multiple |
|---|---:|---:|---:|---:|---:|---:|---:|
| JJJ | 469 | 461 | 409 | 383 | 118,959 | 157 | 226 |
| JJS | 469 | 461 | 408 | 379 | 118,959 | 157 | 222 |
| JSJ | 469 | 458 | 403 | 378 | 118,916 | 157 | 221 |
| JSS | 469 | 458 | 403 | 376 | 118,916 | 155 | 221 |
| SJJ | 470 | 461 | 406 | 379 | 118,719 | 158 | 221 |
| SJS | 470 | 461 | 405 | 376 | 118,720 | 158 | 218 |
| SSJ | 470 | 457 | 401 | 376 | 118,609 | 158 | 218 |
| SSS | 470 | 457 | 401 | 372 | 118,610 | 156 | 216 |

SJJ gained 64 and lost 17 article hits against SSS. It gained 92 and
lost 41 against JSS. Both lower bounds were positive. In conversations
SJJ gained 13 and lost six against SSS, and gained 13 and lost ten
against JSS. Neither interval excluded zero. Even the best observed
conversation total here, 383 for JJJ, trails the 388 with means in
F625. That gap is descriptive.

## Marginal effects

In each cell the count is net additional complete cases. Brackets
are paired 95% bootstrap intervals in **percentage points**, using
20,000 draws of articles or labeled histories with seed 657.
The first three rows average the effect of changing one cut from
S to J across all six orders. They sum to JJJ minus SSS, verified
per question. The remaining rows show each actual exchange and
the selected joint contrasts. No multiplicity correction.

| Change | Articles | Open histories |
|---|---:|---:|
| Octets | -7.5 [-0.29, +0.10] | +3.5 [-0.25, +1.81] |
| Quartets | +32 [+0.21, +0.56] | +4 [-0.50, +2.27] |
| Pairs | +10.5 [-0.01, +0.26] | +3.5 [-0.07, +1.67] |
| JJJ-SJJ | -12 [-0.36, +0.07] | +4 [-0.21, +2.13] |
| JJJ-JSJ | +30 [+0.18, +0.53] | +5 [-0.64, +2.77] |
| JJJ-JJS | +10 [-0.04, +0.28] | +4 [+0.00, +1.91] |
| JJS-SJS | -8 [-0.31, +0.11] | +3 [-0.43, +1.70] |
| JJS-JSS | +29 [+0.17, +0.53] | +3 [-0.85, +2.34] |
| JSJ-SSJ | -5 [-0.24, +0.12] | +2 [-0.64, +1.70] |
| JSJ-JSS | +9 [-0.04, +0.25] | +2 [-0.64, +1.70] |
| JSS-SSS | -4 [-0.23, +0.13] | +4 [-0.43, +2.13] |
| SJJ-SSJ | +37 [+0.25, +0.64] | +3 [-0.85, +2.34] |
| SJJ-SJS | +14 [+0.02, +0.31] | +3 [-0.43, +1.70] |
| SJS-SSS | +33 [+0.20, +0.60] | +4 [-0.64, +2.34] |
| SSJ-SSS | +10 [-0.01, +0.25] | +4 [-0.43, +2.13] |
| JJJ-SSS | +35 [+0.11, +0.71] | +11 [+0.43, +4.47] |
| SJJ-SSS | +47 [+0.33, +0.79] | +7 [-0.21, +3.40] |
| SJJ-JSS | +51 [+0.33, +0.89] | +3 [-1.28, +2.55] |
| JJJ-JSS | +39 [+0.23, +0.70] | +7 [-0.21, +3.19] |

## Verification and scope

The gate checked both original endpoints, rankings, costs and
split identities against the frozen evidence. Synthetic checks
covered ties, inactive branches with high scores and interacting
cuts. Independent replay reproduced the eight paths from exhaustive
score tables. They cost 23,764,224 diagnostic scores on articles
and 1,386,321 on histories. The latter have 503,731 windows,
1,547,461,632 bytes of leaf vectors, 11,590,056 bytes of index
data and 1,355,658,240 bytes of summaries **per model** in total.
A mixed policy may need both sets. This was an offline comparison.
It establishes neither a speedup nor a cause at training time.
Both endpoints were known. Test any middle-only prescription on
fresh sources before changing defaults.

Run from this directory with the F619 and F625 assets in their
original locations. Use a fresh OUT for reproduction.

```sh
make setup check OUT=/tmp/stages-new
make test audit OUT=/tmp/stages-new
```

[Outputs](file:///home/user/data/research/llm-fundamentals/exp_00657/001_stages/)
include qualification.json, the eight paths, validated.json,
audit.json with all gains and losses, and outputs.sha256.
See [the campaign](../../MEMORY_SIX_HOURS.md).
