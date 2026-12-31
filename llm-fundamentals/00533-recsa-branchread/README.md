# F533 · Better search coverage yielded three more reader wins

**The shortlist passed. First choices and actual answers failed the transfer tests.**
[Plan](../tasks/00521-recsa-branchread.md) · [Checks](../tasks/00521-recsa-branchread.json)
· [Runner](../dev/recsa_branchread.py) · [Measures](../dev/recsa_branchmass.py)
· [Tests](../dev/test_recsa_branchread.py) · [CPU audit](../dev/audit533.py)
· Source `2a1d2844` · Tag `exp/00533`
· [Verified results](/home/user/data/research/llm-fundamentals/exp_00533/001_branchread/verified.json)

The learned parent brought the right group into the final eight
in **235 of 384 stories**, up from 210. First choices rose from
123 to 127. Actual answers rose from 95 to 98. The reader gained
eight net wins on early introductions and **lost five on later ones**.
A better shortlist still needs a reliable way to choose one memory.

## What transferred

Reuse [F529](../00529-recsa-branch/README.md)'s frozen Residual
merger after 4,096 updates. It combines each pair of children with
a learned weight and a correction shared across the tree. Mean
uses the normalized sum of descendant keys. Keep [F520](../00520-recsa-mining/README.md)'s
Hard locator vectors, median partitions, leaf scores and beam
width eight identical. Exchange learned messages between siblings
as a damaged search control. The query never enters the merger.

[F528](../00528-recsa-openings/README.md)'s other 384 open stories
form 192 matched sets, each with an introduction within the first
24 subwords near a paragraph break and one later without a nearby
break. Match on names, shard, original gap band and amount of
leading text. There are 15,360 unrelated subwords split between
a lead and an interruption. Different stories may also differ in
character role and wording. A stratum difference need not be
caused by proximity to the opening.

Retrieve a single earlier group using the masked last 32 visible
subwords. Raw keeps the best cosine. Key adds [F526](../00526-recsa-keyprior/README.md)'s
stored scalar to cosine divided by .07 on just the eight finalists.
The full Scan controls use every eligible mention. At the supplied
question, Age4 opens the aligned group of eight and places its keys
128 to 121 positions back as in [F516](../00516-recsa-transferage/README.md).
The group containing the earlier edited name counts as a hit.
The locator sees the same masked inputs for both edits.

## Where the gain went

| Search | Among eight | First group | Exact name position | Scan winner among eight | Correct groups among eight the reader could use |
|---|---:|---:|---:|---:|---:|
| Mean Raw | 210 | 123 | 100 | 280 | 150 |
| Residual Raw | 235 | 127 | 106 | 296 | 159 |
| Damaged Raw | 38 | 28 | 24 | 46 | 23 |
| Mean Key | 210 | 139 | 112 | 254 | 150 |
| Residual Key | 235 | 138 | 114 | 292 | 159 |
| Damaged Key | 38 | 30 | 27 | 36 | 23 |
| Scan Raw | 289 | 142 | 124 | 384 | 188 |
| Scan Key | 308 | 163 | 138 | 384 | 206 |

The last column intersects shortlist hits with supplied-address
successes. Residual reached nine additional usable groups net.
The early count rose from 92 to 104 and the later count **fell
from 58 to 55**, even though the later shortlist count rose from
98 to 104. A correct proposal alone cannot guarantee recall.

| Residual minus Mean | Early /192 | Later /192 | Net /384 | New / lost |
|---|---:|---:|---:|---:|
| Among eight | +19 [9, 29] | +6 [−5, 17] | +25 [12, 39] | 41 / 16 |
| Raw first hit | +12 [5, 19] | −8 [−15, −2] | +4 [−5, 13] | 14 / 10 |
| Raw strict win | +8 [2, 14] | −5 [−10, 0] | +3 [−4, 11] | 10 / 7 |
| Key first hit | +10 [1, 19] | −11 [−18, −5] | −1 [−11, 9] | 16 / 17 |
| Key strict win | +6 [−2, 14] | −9 [−15, −4] | −3 [−12, 6] | 11 / 14 |

The gates required net gains of 15, ten and eight for shortlist,
first hit and strict win respectively, a positive lower 95% bound,
no net loss on Later and at most 2% more tree comparisons.
Only shortlist coverage passed. Brackets are paired percentiles
over 5,000 resamples of whole matched sets, seed 5331. Early
minus Later changes in reader wins were +13 [5, 22] for Raw
and +15 [5, 26] for Key.

## What the reader predicted

Both edits must favor the corresponding name for a strict win.
First requires the right name to win among all 10,000 wordpieces.
Both first requires that outcome under both edits.

| Read | Early strict | Later strict | Total strict | First /768 | Both first /384 | Same Scan wins |
|---|---:|---:|---:|---:|---:|---:|
| Age4 | 0 | 0 | 0 | 31 | 0 | — |
| Supplied address | 148 | 103 | 251 | 203 | 67 | — |
| Mean Raw | 61 | 34 | 95 | 109 | 28 | 88/105 |
| Residual Raw | 69 | 29 | 98 | 116 | 33 | 94/105 |
| Mean Key | 72 | 35 | 107 | 115 | 31 | 94/119 |
| Residual Key | 78 | 26 | 104 | 116 | 33 | 100/119 |
| Scan Raw | 74 | 31 | 105 | 117 | 33 | — |
| Scan Key | 88 | 31 | 119 | 122 | 34 | — |

All correct groups produced exactly the supplied-address forecasts.
One Mean Key miss on Later still won, as in F528. Every Residual
win required a hit. Adding Key to Residual gave +6 [−3, 15] strict
wins, split +9 early and −3 later. Residual Raw kept all 28 both-first
wins of Mean Raw and added five, all early. Those comparisons are
diagnostic. No new weights were trained.

## Work and checks

Residual used 46,142 node scores versus Mean's 46,203, Damaged's
46,025 and Scan's 244,954. The Residual count is 18.84% of Scan.
These counts cover tree search only. Key reranking recalculates
3,072 finalist dots and adds 3,072 stored scalars per tree method.
It also needs the scalar model and one extra float per leaf.

Both trees store the same 128-value vectors. Including float64
leaves, routing vectors, links and indices, the mean bank occupied
1.64 MiB. The 49,536 shared float32 parameters add 198,144 bytes.
The implementation first computes the regular index. Across
all banks it then processes 391,936 internal rows with the learned
model, including 147,750 one-child rows whose result is discarded.
Its three linear maps require 49,280 multiply-accumulates per row,
roughly 19.3 billion total before activation and normalization.
No claim of end-to-end speedup.

Use the [Makefile](Makefile) with the archived dependencies,
a fresh OUT and a 3090. Run `make test preflight`, inspect and
admit, then `make run verify`. Both F529 rankings, original Mean
paths and costs, causal views, paired strata, first eight original
Mean predictions for each ordering and pilot controls reproduced.
The pilot solved 26/32 with the true address and zero with a
wrong address. Retain archived Mean and Scan controls. The 768 new
Residual requests required 512 unique story-address reads, each
with two edits. Fresh replay, independent CPU reconstruction and
both development suites passed. The panel and prior results
informed these tests. Keep the closed exam sealed.
