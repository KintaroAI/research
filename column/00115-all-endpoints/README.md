# c/00115 · Will competing with every route repair a hidden visual address error?

**Complete · 2026-12-29** · Source `c/00115` (`1481231f`) · [Plan](../tasks/00106-all-endpoints.md) (`e61c20e4`) · [Runner](../dev/all_endpoints.py) · [Makefile](Makefile)

**Yes on both starts.** Competing with all six pairs during practice
recovered [C114](../00114-cue-endpoints/README.md)'s missing visual
addresses. On 11402 the selector went from 240 to **480/480** individual
addresses and from 75% to **100%** on both side and diagonal requests.
It fixed 3,840 side and 1,920 diagonal answers without losing any.
The other start stayed perfect. This held separately on C114 scenes
and fresh scenes, with both the attention and linear senders.

The gain cost more mistakes in practice. All also had access to
predictions for the diagonals during training. Only the four sides
were requested and supervised.

[Compare the same request under both rules](/home/user/data/research/column/exp_00115/001_all_endpoints/comparison.html) · [All counts and costs](/home/user/data/research/column/exp_00115/001_all_endpoints/summary.json) · [Independent reconstruction](/home/user/data/research/column/exp_00115/001_all_endpoints/run_verified.json)

## One change in the loss

On each 40 × 40 marker board, [C113](../00113-patch-logic/README.md)'s
frozen sender writes 16 three-number vectors. The frozen receiver
compares two groups of four. The selector gets two 16 × 16 symbol
tiles. It reads one at a time with the same 474-parameter cell. Each
read produces four address scores. For ordered pair (i, j) add the
first tile's score at i to the second tile's score at j.

**Mask** and **All** both evaluate the four sides and two diagonals
on the frozen receiver for every training board. Both see exactly
eight requests, one for each direction of each side. Mask uses
C114's eight ordered candidates, discarding diagonal scores and
outputs. All allows 12 ordered candidates, including the diagonals.
For each practice answer, average the frozen likelihoods of that bit
using softmax weights on the allowed pair scores. Minimize the
negative log of this average. Only the selector can learn.

No diagonal request, true diagonal label or address label enters the
updates. The frozen reader is competent at the diagonal comparisons.
All can use its predictions there. A successful result concerns
unpracticed requests. The individual objects, candidate routes and
comparisons are all familiar.

## Matched practice and two evaluations

Reuse C114's two initializations, two symbol keys and two streams of
2,048 scenes each. At each of 512 Adam updates at 0.005, draw four
scenes. Render all 16 marker assignments per scene. Record the best
permitted route and its answer before updating. The two rules get
the same 262,144 answers per fit. Each pays for 196,608 frozen
comparison calls versus 131,072 in C114. Contrast, the primary
sender, and Linear use their respective frozen C113 receivers.

At test let all 12 routes compete for every request, commit to one
ordered pair, then read only its two groups. Check 120 previously
examined C114 scenes and 120 fresh ones per start. Both sets balance
the same 12 held placements ten times per corner and per symbol.
All marker and symbol offsets have odd sums at test and even sums in
practice. Each scene repeats its four symbol tiles and its background
across 16 boards and 12 requests per board. Thus 960 side choices
and 480 diagonal choices determine 23,040 answers in each evaluation.
Those answers share evidence. Only the scenes are fresh on the second
evaluation. Neither the starts nor the keys are new.

## Qualification

All [136 prerequisites](/home/user/data/research/column/exp_00115/001_all_endpoints/evidence.json)
passed. The 96 C114 checks covered the 26 even and 24 odd setup scenes,
all four frozen networks, both symbol keys, marker and address recovery,
known routes, fixed and scrambled controls and response to changed
cues. The known selector recovered all 38,400 ordinary answers. The
separate verifier agreed across all 76,800 ordinary and exchanged calls.

Forty more checks covered the new candidate path. Every side and
diagonal prediction survived, including the smallest groups of 96
odd or 104 even examples per ordered input. Starting at equal scores,
raising one diagonal score by 12 left Mask's loss unchanged. All's
weakest increase across eight ordered requests was 4.510 to 4.534
nats depending on the pilot and network, above the one-nat minimum.
The largest mean-loss or route-gradient discrepancy against the
analytic calculation was below 0.0000001 against the 0.00001 limit.
[A separate probability-space calculation](/home/user/data/research/column/exp_00115/001_all_endpoints/setup_verified.json)
also passed before [admission](/home/user/data/research/column/exp_00115/001_all_endpoints/admit.log).

## When did the new choice set help?

Mask matched all four C114 runs exactly at each saved checkpoint,
including every parameter array, all 512 batch mean losses, live
errors and held scores. All started at the same weights as Mask.
The following counts are on the fresh scenes. Each triplet gives
individual addresses out of 480, correct side answers out of 15,360
and correct diagonal answers out of 7,680. Both senders gave these
counts.

| Start and rule | Initial | 16 | 64 | 256 and 512 |
|---|---:|---:|---:|---:|
| 11401 Mask | 60 / 8,832 / 3,856 | 110 / 8,656 / 4,384 | 220 / 11,664 / 4,640 | 480 / 15,360 / 7,680 |
| 11401 All | 60 / 8,832 / 3,856 | 80 / 9,280 / 3,952 | 190 / 11,664 / 4,320 | 480 / 15,360 / 7,680 |
| 11402 Mask | 120 / 8,848 / 4,352 | 218 / 10,912 / 5,008 | 240 / 11,520 / 5,760 | 240 / 11,520 / 5,760 |
| 11402 All | 120 / 8,848 / 4,352 | 203 / 12,096 / 4,160 | 270 / 13,440 / 4,320 | 480 / 15,360 / 7,680 |

At 64 on 11402, All got 1,920 more sides but 1,440 fewer diagonals
than Mask. At the next check, 256, both families were perfect.
The archived scenes showed the same final counts. In the earlier
checks the two senders differed only on exchanged side requests at
16 on 11401 All in the archived set (9,088 correct with Contrast,
9,104 with Linear).

### Registered decision at 512

Require both Contrast starts to pass on each split. Retain C114's
99% standalone address, answer and ordered route floors, 95% in every
ordered route × input group and 96% whole images. Require a perfect
oracle, at least 20 points over both fixed controls, 48–52% after
exchanging cues and at least 98% response to changed targets. All
must gain at least 20 points over Mask on 11402 in each family and
lose at most one point on 11401.

**All met every margin.** For either start and split it chose the
right ordered pair on 960/960 side and 480/480 diagonal decisions.
Every group scored 480/480. All 1,920 images had all 12 answers right.
The gains were 25 points on 11402 and zero on 11401. With Linear,
the same final criteria passed.

| Control on either split | Sides / 15,360 | Diagonals / 7,680 |
|---|---:|---:|
| Known addresses | 15,360 | 7,680 |
| Always compare the top pair | 9,600 | 3,840 |
| Best constant per image and request family | 9,600 | 5,760 |
| Mask 11402, exchanged cues | 7,680 | 5,760 |
| All, either start, exchanged cues | 7,680 | 3,840 |

Exchanging the two tiles for the other pair of the same kind keeps
the target fixed for scoring and preserves the frequency of every
request. Relative to the answer requested by the substituted tiles,
7,680 side and 3,840 diagonal targets should flip. All flipped all
of them and preserved every other answer. Mask 11402 flipped 3,840
and zero respectively. Its 75% on diagonals matched the upper bound
for ignoring cues, even after exchanging them.

## What it cost

| Start | Practice errors with Mask | Practice errors with All | Contrast seconds, Mask / All | Linear seconds, Mask / All |
|---|---:|---:|---:|---:|
| 11401 | 13,584 | 16,272 | 10.88 / 9.28 | 9.12 / 8.84 |
| 11402 | 4,256 | 9,344 | 10.34 / 10.12 | 9.29 / 9.20 |

Each sender gave the tabulated live error counts. The wider choice
set let more wrong routes win before the weights settled. The two
arms both used six candidate evaluations. C114's original implementation
used four. Times include training and snapshot capture on one RTX 3090,
excluding archive writes and held evaluation. Mask ran first. Do not
infer a speed advantage from these single measurements.

Both fits retained 474 trainable parameters, 967 optimizer scalars
including counters and either 920 or 1,224 frozen parameters. Peak
training allocations were 80,808,448 bytes for Contrast and 70,279,680
for Linear. At test the hard selector still calls the frozen receiver
once per request.

## Audit, limits and next question

The [separate NumPy checker](../dev/check_all_endpoints.py) rebuilt
the fields, predictions, paired gains, controls and decision.
All 230,400 ordered selections and 3,686,400 binary decisions across
both arms, two evaluations, two senders, two starts, five checkpoints
and the exchanged requests agreed. The largest address score difference
was below 0.000060. Within each checkpoint every winning margin exceeded
the largest possible change in that margin from the measured numerical
discrepancies. The same author wrote both implementations.

All competitive routes came from a short supplied list. The board
reader, grouping, two-tile format and mapping within each start stayed
fixed. This experiment used only two starts, one of which motivated
the intervention. The result supports keeping all candidates for
this four-corner problem. It leaves open the cost of many possible
groups and whether the same cells can support a further comparison.
A proposed test would freeze these selectors and train one tiny
reader on the outputs of two independently cued boards.

## Reproduce

The [specification](../tasks/00106-all-endpoints.json) pins the C113
weights, C114 snapshots, training hashes and reports. See the
[environment and runner digest](/home/user/data/research/column/exp_00115/001_all_endpoints/run.json)
and [training log](/home/user/data/research/column/exp_00115/001_all_endpoints/run.log).
From this directory `make test verify view` checks the saved work
and regenerates the [replay](../dev/all_endpoints_view.py). All
[51 tests](/home/user/data/research/column/exp_00115/001_all_endpoints/test-final.log)
passed including [eight new fixtures](../dev/test_all_endpoints.py).
[Browser checks](/home/user/data/research/column/exp_00115/001_all_endpoints/browser.log)
tested 800 displayed choices across the two controls and exercised
widths from 320 to 1,280 pixels. For an authorized new reproduction,
export a fresh `OUT`, run `make setup` and follow the
[lab procedure](../../LAB.md#admit-one-proposal) before
`make run verify view` with the same destination.
