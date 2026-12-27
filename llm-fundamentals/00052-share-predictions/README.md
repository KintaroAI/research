# F00052 · Can the Transformer help the tree at a change of text?

**Complete · 2026-12-27** · [Plan](../tasks/00039-share-predictions.md) · [Code](../dev/share_predictions.py) · [Makefile](Makefile)

**Yes.** A fixed mixture of 75% tree and 25% Transformer earned the lowest
whole-stream loss of the five forecasts in all 16 mixed streams. After moving
the switches to spaces, it saved 0.0364–0.0365 bits per character on the two
long primary streams. Almost all that gain came from Shakespeare. TinyStories
cost up to 0.00186 extra.

**The earlier explanation needs revisiting.** The Transformer on its own
had beaten the tree immediately after changes in all eight original streams.
With word boundaries that happened in only one. The mixture still helped
in the first eight characters and later in every stream.

[Inspect all paired switches](/home/user/data/research/llm-fundamentals/exp_00052/comparison.html) · [Results](/home/user/data/research/llm-fundamentals/exp_00052/summary.json) · [Independent checks](/home/user/data/research/llm-fundamentals/exp_00052/audit.json)

## Two frozen forecasts

Use the [F00050](../00050-new-passages/README.md) models and passages.
S means normalized Shakespeare and G means GPT-4 TinyStories. Primary has
32,768 characters per source and confirmation has 12,288. The confirmation
repeats the schedule intervention on the shorter set already seen in F00050.
All material is open. The two starting orders reuse the same characters.

The cautious [tree](../00049-cautious-branches/README.md) combines counts
for endings up to eight characters long. Each shorter prediction receives
weight eight times the number of different next characters at that ending.
The [joint Transformer](../00033-matched-writing/README.md) sees 8–128
characters. We renormalize its forecasts over lowercase letters and space.
The tree trained on one pass of each source, the Transformer on about 5.33
passes each in alternating batches. Together they use 39.18 MiB of prediction
arrays. Every mixture evaluates both predictors at every target.

The planned **75/25** forecast averages their probabilities with weight 0.75
on the tree. **50/50** gives each equal weight. **Filter** begins at equal
weights and adjusts them after each observation using both likelihoods and a
1/256 chance of changing branches. There was no search over weights, learning,
reset, label or change signal. We used the first eight characters as context
once per stream.

## Main result at word boundaries

Lower bits per character are better. Savings are the tree's loss minus the
75/25 loss. Each mixed row includes 65,528 primary or 24,568 confirmation
targets. The number before the starting source is the visit scale.

| Stream | Tree | Joint 27 | 75/25 | 50/50 | Filter | Savings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Primary 512-S | 1.81283 | 2.03883 | 1.77632 | 1.80549 | 1.79868 | 0.03651 |
| Primary 512-G | 1.81357 | 2.04291 | 1.77718 | 1.80713 | 1.79995 | 0.03640 |
| Primary 64-S | 1.83997 | 2.07532 | 1.80295 | 1.83375 | 1.82644 | 0.03702 |
| Primary 64-G | 1.84137 | 2.07597 | 1.80405 | 1.83468 | 1.82721 | 0.03732 |
| Confirmation 512-S | 1.90018 | 2.09503 | 1.83564 | 1.86177 | 1.87279 | 0.06453 |
| Confirmation 512-G | 1.90114 | 2.09792 | 1.83521 | 1.86155 | 1.87407 | 0.06594 |
| Confirmation 64-S | 1.92639 | 2.12405 | 1.86127 | 1.88809 | 1.90007 | 0.06512 |
| Confirmation 64-G | 1.93188 | 2.12406 | 1.86366 | 1.88991 | 1.90581 | 0.06822 |

All four long gains exceeded 0.02. All four short streams gained too, and
none of the 16 source scores lost more than the allowed 0.02. The primary
TinyStories share lost a little in all four streams. Confirmation showed
gains on both sources. The fixed choice passed all 24 checks.

## What helped and when?

Each cell is the gain of 75/25 over the tree. S and G use all targets from
that source in the new schedule. Early means the first eight targets after a
real source change. Later means the rest until the next change. The initial
visit is included in overall and source scores only.

| Stream | S | G | Early original | Early new | Later original | Later new |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Primary 512-S | 0.07473 | -0.00170 | 0.76147 | 0.08902 | 0.03532 | 0.03578 |
| Primary 512-G | 0.07465 | -0.00186 | 0.89645 | 0.10385 | 0.03722 | 0.03640 |
| Primary 64-S | 0.07455 | -0.00050 | 0.79876 | 0.11473 | 0.03199 | 0.03190 |
| Primary 64-G | 0.07550 | -0.00087 | 0.85583 | 0.11024 | 0.03276 | 0.03269 |
| Confirmation 512-S | 0.12041 | 0.00869 | 1.10770 | 0.03907 | 0.06513 | 0.06482 |
| Confirmation 512-G | 0.12327 | 0.00857 | 1.04518 | 0.30327 | 0.06593 | 0.06579 |
| Confirmation 64-S | 0.12121 | 0.00906 | 0.86873 | 0.10283 | 0.06206 | 0.06281 |
| Confirmation 64-G | 0.12662 | 0.00978 | 0.98581 | 0.15841 | 0.06392 | 0.06266 |

On the original streams the biggest benefits came at the abrupt joins.
Moving the cuts reduced the mixture's advantage there. Its later performance
changed little. For example, at scale 64 starting with S on primary passages,
the early saving fell from 0.79876 to 0.11473. The later saving changed from
0.03199 to 0.03190.

The table below gives absolute losses on those first eight targets. The
Transformer alone retained its lead over the tree only in the long
confirmation stream starting with G. The mixture beat either individual
forecast in this interval in all eight new streams.

| Stream | Original tree | Original Joint | Original 75/25 | New tree | New Joint | New 75/25 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Primary 512-S | 4.2401 | 3.8033 | 3.4786 | 2.3925 | 2.5260 | 2.3035 |
| Primary 512-G | 4.4045 | 3.8261 | 3.5080 | 2.4588 | 2.5583 | 2.3550 |
| Primary 64-S | 4.2630 | 3.7339 | 3.4643 | 2.5363 | 2.6007 | 2.4216 |
| Primary 64-G | 4.3985 | 3.7846 | 3.5427 | 2.4988 | 2.5744 | 2.3886 |
| Confirmation 512-S | 4.5541 | 3.8937 | 3.4464 | 2.3506 | 2.5425 | 2.3115 |
| Confirmation 512-G | 4.7579 | 3.9190 | 3.7127 | 3.0350 | 2.9363 | 2.7317 |
| Confirmation 64-S | 4.4520 | 3.8167 | 3.5833 | 2.4874 | 2.5938 | 2.3846 |
| Confirmation 64-G | 4.5229 | 3.7474 | 3.5371 | 2.5296 | 2.5423 | 2.3712 |

The weaker individual predictor can still help when it assigns probability
to answers the stronger predictor underrates. For instance, at the first
original long primary switch starting on S, the tree spent 25.45 bits on
the first character after the cut. Joint spent 10.76. Giving Joint a quarter
of the probability mass brought that cost down to 12.76. The viewer opens
on this switch and shows how moving the cut changes the two histories.

## Matching the visits

We recreated the original schedule, retaining consecutive visits from the
same source. For each source separately we moved internal visit endpoints
to positions immediately after spaces. Dynamic programming minimized total
absolute movement with strictly increasing endpoints and earlier positions
preferred on ties. Independent nearest choices collided on one source
in each short confirmation schedule.

Mean and maximum are absolute movements in characters over internal
within-source endpoints, including those that stayed put. The two columns
after Changes count actual switches immediately after spaces.

| Stream | Visits | Changes | Original | New | Moved / eligible | Mean | Maximum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Primary 512-S | 124 | 71 | 15 | 70 | 96 / 122 | 1.32 | 4 |
| Primary 512-G | 124 | 71 | 11 | 70 | 96 / 122 | 1.34 | 5 |
| Primary 64-S | 1014 | 509 | 112 | 508 | 790 / 1012 | 1.35 | 6 |
| Primary 64-G | 1014 | 509 | 103 | 508 | 813 / 1012 | 1.43 | 5 |
| Confirmation 512-S | 48 | 25 | 4 | 24 | 40 / 46 | 1.70 | 5 |
| Confirmation 512-G | 48 | 25 | 4 | 24 | 39 / 46 | 1.48 | 4 |
| Confirmation 64-S | 388 | 182 | 35 | 181 | 304 / 386 | 1.46 | 6 |
| Confirmation 64-G | 388 | 182 | 36 | 181 | 306 / 386 | 1.32 | 6 |

Across all eight schedules, 2,484 of 3,132 internal endpoints moved.
The number of changes after spaces rose from 320 to 1,566 out of 1,574.
In each stream the last switch still joined two letters because one source
had ended. We kept those eight changes in all scores. The new streams
contained no doubled spaces. Every source reconstructed exactly in its
original order. The role sequence and change counts were fixed, while
1,332 switch times moved. This also changes neighboring characters and
can shift the Transformer's block position.

## Original streams and uninterrupted checks

The planned early stop required costs above 0.02 on both long original
primary streams. Both showed gains, so all comparisons ran. S and G
without a visit scale denote uninterrupted passages. Every reference
loss matched the corresponding saved F00050 array.

| Stream | Tree | Joint 27 | 75/25 | 50/50 | Filter | Savings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Primary S | 2.28480 | 2.47709 | 2.21254 | 2.22982 | 2.26067 | 0.07226 |
| Primary G | 1.33406 | 1.60300 | 1.33547 | 1.37799 | 1.33226 | -0.00141 |
| Primary 512-S | 1.83050 | 2.05337 | 1.78862 | 1.81779 | 1.81300 | 0.04188 |
| Primary 512-G | 1.83228 | 2.05481 | 1.78822 | 1.81756 | 1.81460 | 0.04406 |
| Primary 64-S | 1.96048 | 2.15917 | 1.88088 | 1.90989 | 1.92295 | 0.07960 |
| Primary 64-G | 1.97284 | 2.16577 | 1.88912 | 1.91717 | 1.93193 | 0.08372 |
| Confirmation S | 2.42059 | 2.56032 | 2.29868 | 2.31023 | 2.37295 | 0.12191 |
| Confirmation G | 1.37240 | 1.62481 | 1.36369 | 1.40448 | 1.36784 | 0.00871 |
| Confirmation 512-S | 1.92045 | 2.10821 | 1.84692 | 1.87273 | 1.88922 | 0.07353 |
| Confirmation 512-G | 1.91619 | 2.10389 | 1.84406 | 1.86977 | 1.88419 | 0.07212 |
| Confirmation 64-S | 2.05359 | 2.21001 | 1.94379 | 1.96792 | 2.00349 | 0.10981 |
| Confirmation 64-G | 2.06168 | 2.20749 | 1.94324 | 1.96696 | 2.00366 | 0.11843 |

This is a next-character prediction result on two familiar sources.
The change in switch behavior suggests that artificial cuts mattered,
but leaves the role of context length, differing training exposure and
uncertainty open. The mixture requires both forecasts. These tests
cannot establish word understanding or how long either predictor
retains knowledge during continued learning.

## Verification

Run `make test run verify page` with the four source archives listed in
the Makefile and the local F00033 corpora. CPU only. All 21 tests passed.
The second run reproduced every saved array and summary. The
[independent check](../dev/check_share_predictions.py) covered all 810,848
scored positions including repeated uses of the same passages. It checked
the schedule, literal text order, independent probability arithmetic and
float64 Transformer inference. Maximum Transformer error was under 0.000053
bits per target. All 2,540 sampled full distributions normalized, with
observed-answer errors under 0.000011 bits. No mixed or pure stream shared
a 128-character substring with training. Browser checks covered three
screen widths, 40 chart selections and 4,722 paired character views.
