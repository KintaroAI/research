# F474 · Fixing a mismatch can make old records dominate retrieval

**Both methods passed oldest-date repair and failed balance.**
[Plan](../tasks/00462-subword-keychain.md) · [Checks](../tasks/00462-subword-keychain.json)
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00474/001_keychain/verified.json)

**The ridge maps made the oldest target available 325 times
instead of once, while the newest targets fell from 503 to 41.**
Every date had 1,536 questions. Both chained methods recovered
at least half the oldest coverage loss, with positive savings
on those questions. Neither maintained 80% of the rebuilt
index's coverage and gains across the whole archive.

Keeping the old learned keys in place and mapping each new
query into their coordinates changed which dates won. The
improvement on the oldest passages came largely from how
they competed with the other dates. In a bank containing
**only** the oldest records, ridge coverage actually fell
from 117 to 92.

## Where the improvement came from

The table counts the writing date of each final selection across
9,216 searches with the target present. Each writing date was
correct for exactly 1,536. The last column counts how often the
correct address reached the candidate list, regardless of which
passage eventually won.

| Method | G0 | G1 | G2 | G3 | G4 | G5 | Correct address offered |
|---|---:|---:|---:|---:|---:|---:|---:|
| Saved | 2 | 1,465 | 1,878 | 1,868 | 2,053 | 1,950 | 2,216 |
| Shift | 3,047 | 1,623 | 1,358 | 1,194 | 1,085 | 909 | 1,754 |
| ChainOrth | 3,799 | 1,513 | 1,146 | 1,045 | 929 | 784 | 1,637 |
| ChainRidge | 7,882 | 642 | 237 | 181 | 161 | 113 | 644 |
| DirectOrth | 3,752 | 1,550 | 1,146 | 1,053 | 941 | 774 | 1,629 |
| DirectRidge | 7,763 | 675 | 264 | 202 | 181 | 131 | 665 |
| WrongOrth | 2,727 | 354 | 84 | 336 | 492 | 5,223 | 667 |
| WrongRidge | 9,142 | 66 | 0 | 0 | 0 | 8 | 79 |
| Fixed | 1,534 | 1,538 | 1,539 | 1,534 | 1,536 | 1,535 | 2,262 |
| Refresh | 1,541 | 1,536 | 1,536 | 1,531 | 1,535 | 1,537 | 2,690 |

G5's own scores stayed unchanged under all seven adjustments.
Only its competitors' scores moved. In the uncontrolled mix,
the oldest records won just twice. After chained ridge they
won 7,882 times. With deliberately broken anchor pairings they
won 9,142 times, while the oldest true address made only 75
top-eight lists. This is why a change in the number of wins by
date cannot establish useful alignment.

Even the one-step DirectRidge drew 7,763 selections to the
oldest date. Accumulating five transformations cannot by itself
explain that bias. The equal mean shift alone recovered G0 from
one to 245 offered targets. Adding rotations raised it to 274,
but overall coverage fell from 1,754 with Shift to 1,637.
Averaging gains equally over the dates gave 0.05946 bits per
subword with Saved, 0.04459 with Shift, 0.04110 with ChainOrth
and 0.01578 with ChainRidge. Refresh reached 0.06961.

Recovering the coordinates of a literal fragment also did not
predict how well the key would find a related but different
passage. DirectRidge found 7,981 of 8,192 held-out G0 fragment
matches, yet it offered only 89 of 1,536 related passages in
the all-G0 bank. The former test uses an entire key for one
identical 16-ID piece. The latter query averages two **later**
pieces and the stored record averages four pieces.

## What each query could find

Count of questions where the target appeared among eight
candidates in the mixed bank, out of 1,536. The date is the
writing date of the correct passage.

| Method | G0 | G1 | G2 | G3 | G4 | G5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Saved | 1 | 326 | 417 | 458 | 511 | 503 |
| Shift | 245 | 328 | 310 | 311 | 293 | 267 |
| ChainOrth | 274 | 297 | 281 | 277 | 266 | 242 |
| ChainRidge | 325 | 105 | 65 | 56 | 52 | 41 |
| DirectOrth | 258 | 304 | 279 | 281 | 264 | 243 |
| DirectRidge | 320 | 108 | 73 | 61 | 55 | 48 |
| WrongOrth | 28 | 6 | 3 | 2 | 10 | 618 |
| WrongRidge | 75 | 1 | 0 | 0 | 0 | 3 |
| Fixed | 377 | 377 | 377 | 377 | 377 | 377 |
| Refresh | 447 | 449 | 448 | 450 | 448 | 448 |

G0 in detail. One date uses an all-G0 bank. Held out checks
whether an identical 16-ID training fragment retrieved itself
from 1,024 same-date fragments across eight banks. The remaining
columns count indirect questions out of 1,536. A lexical miss
means F457 lexical retrieval missed this target, out of 585
such questions.

| Method | Held out / 8,192 | One date | Mixed | Selected | Exact | Shifted | Lexical misses found |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Saved | 4037 | 117 | 1 | 1 | 1 | 18 | 0 |
| Shift | 5137 | 120 | 245 | 245 | 231 | 15 | 71 |
| ChainOrth | 6396 | 124 | 274 | 274 | 256 | 13 | 76 |
| ChainRidge | 7610 | 92 | 325 | 325 | 310 | 3 | 86 |
| DirectOrth | 6632 | 124 | 258 | 258 | 241 | 14 | 68 |
| DirectRidge | 7981 | 89 | 320 | 320 | 304 | 3 | 87 |
| WrongOrth | 1 | 9 | 28 | 28 | 26 | 5 | 8 |
| WrongRidge | 8 | 13 | 75 | 75 | 71 | 0 | 22 |
| Fixed | — | 377 | 377 | 377 | 355 | 18 | 93 |
| Refresh | — | 447 | 447 | 447 | 425 | 17 | 108 |

## Savings and missing-source costs

Present gain in bits per future subword against Recent. Missing
gives the mean gain across assignments in the other bank. High
counts all wrong high weights there. Hurt is the share of those
missing questions where cost increased, at either starting weight.

| Method | G0 | G1 | G2 | G3 | G4 | G5 | Missing | High | Hurt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Saved | −0.00021 | 0.05293 | 0.06566 | 0.07364 | 0.08346 | 0.08127 | 0.00040 | 4.69% | 85.58% |
| Shift | 0.04230 | 0.05082 | 0.04749 | 0.04561 | 0.04244 | 0.03886 | −0.00002 | 5.31% | 86.27% |
| ChainOrth | 0.04718 | 0.04647 | 0.04157 | 0.03962 | 0.03738 | 0.03439 | −0.00004 | 5.38% | 86.52% |
| ChainRidge | 0.05617 | 0.01370 | 0.00732 | 0.00680 | 0.00585 | 0.00485 | −0.00147 | 6.30% | 88.55% |
| DirectOrth | 0.04438 | 0.04788 | 0.04119 | 0.04041 | 0.03640 | 0.03442 | 0.00004 | 5.32% | 86.45% |
| DirectRidge | 0.05689 | 0.01480 | 0.00865 | 0.00652 | 0.00554 | 0.00519 | −0.00143 | 6.17% | 88.24% |
| WrongOrth | 0.00334 | −0.00110 | −0.00049 | −0.00086 | −0.00090 | 0.10209 | −0.00147 | 6.79% | 87.63% |
| WrongRidge | 0.01048 | −0.00297 | −0.00248 | −0.00281 | −0.00335 | −0.00168 | −0.00260 | 6.18% | 91.03% |
| Fixed | 0.05912 | 0.05894 | 0.05923 | 0.05917 | 0.05909 | 0.05913 | 0.00046 | 5.25% | 85.18% |
| Refresh | 0.06965 | 0.06950 | 0.06918 | 0.06996 | 0.06964 | 0.06971 | 0.00054 | 4.81% | 86.05% |

## Registered differences

Each cell shows the estimate and its paired 95% interval.
G0 coverage differences use percentage points. The first row
subtracts the midpoint of Saved and Refresh.

| G0 condition | ChainOrth | ChainRidge |
| --- | ---: | ---: |
| Half the lost coverage | +3.26 [+1.56, +5.01] | +6.58 [+4.79, +8.37] |
| Over Shift | +1.89 [+0.59, +3.26] | +5.21 [+3.58, +6.90] |
| Over wrong pairs | +16.02 [+14.00, +18.03] | +16.28 [+14.06, +18.49] |
| Savings in bits | +0.04718 [+0.03991, +0.05485] | +0.05617 [+0.04850, +0.06438] |

Balance subtracts 80% of Refresh on each metric. Missing uses
the gain versus Recent. Coverage is in points and both savings
measures use bits per future subword.

| Method and date | Coverage margin | Gain margin | Missing |
| --- | ---: | ---: | ---: |
| ChainOrth G0 | −5.44 [−7.38, −3.41] | −0.00854 [−0.01559, −0.00130] | −0.00050 [−0.00170, +0.00077] |
| ChainOrth G1 | −4.05 [−5.69, −2.49] | −0.00913 [−0.01502, −0.00341] | +0.00075 [−0.00073, +0.00243] |
| ChainOrth G2 | −5.04 [−6.56, −3.52] | −0.01377 [−0.01914, −0.00841] | +0.00027 [−0.00115, +0.00182] |
| ChainOrth G3 | −5.40 [−6.91, −3.96] | −0.01635 [−0.02200, −0.01101] | +0.00019 [−0.00120, +0.00164] |
| ChainOrth G4 | −6.02 [−7.50, −4.62] | −0.01833 [−0.02384, −0.01329] | −0.00097 [−0.00228, +0.00046] |
| ChainOrth G5 | −7.58 [−9.10, −6.12] | −0.02138 [−0.02667, −0.01622] | −0.00001 [−0.00122, +0.00132] |
| ChainRidge G0 | −2.12 [−4.09, −0.16] | +0.00045 [−0.00695, +0.00787] | −0.00184 [−0.00305, −0.00052] |
| ChainRidge G1 | −16.55 [−18.28, −14.91] | −0.04189 [−0.04832, −0.03592] | −0.00115 [−0.00235, +0.00016] |
| ChainRidge G2 | −19.10 [−20.89, −17.37] | −0.04803 [−0.05458, −0.04176] | −0.00090 [−0.00221, +0.00044] |
| ChainRidge G3 | −19.79 [−21.55, −18.03] | −0.04916 [−0.05571, −0.04289] | −0.00170 [−0.00286, −0.00051] |
| ChainRidge G4 | −19.95 [−21.76, −18.23] | −0.04986 [−0.05630, −0.04374] | −0.00208 [−0.00326, −0.00085] |
| ChainRidge G5 | −20.66 [−22.46, −18.88] | −0.05091 [−0.05729, −0.04471] | −0.00115 [−0.00241, +0.00017] |

## Identical held-out fragments

Mean cosine of the mapped G5 vector with its true same-fragment
key by date. Top-one retrieval over each bank is in the archive.

| Method | G0 | G1 | G2 | G3 | G4 | G5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Saved | 0.58167 | 0.89926 | 0.95805 | 0.97780 | 0.98935 | 1.00000 |
| Shift | 0.80217 | 0.92955 | 0.97113 | 0.98530 | 0.99311 | 1.00000 |
| ChainOrth | 0.83116 | 0.93859 | 0.97437 | 0.98694 | 0.99370 | 1.00000 |
| ChainRidge | 0.95045 | 0.97369 | 0.98606 | 0.99108 | 0.99534 | 1.00000 |
| DirectOrth | 0.83438 | 0.93905 | 0.97442 | 0.98694 | 0.99370 | 1.00000 |
| DirectRidge | 0.96030 | 0.97794 | 0.98812 | 0.99203 | 0.99534 | 1.00000 |
| WrongOrth | 0.41234 | 0.32564 | 0.25191 | 0.17588 | 0.27709 | 1.00000 |
| WrongRidge | 0.71360 | 0.55148 | 0.50645 | 0.48561 | 0.47119 | 1.00000 |

## Fit maps without reading any saved messages

[F409](../00409-subword-keymap/README.md) used one writer change
and literal quotes. It found 18.69% top one with an orthogonal map,
19.48% with a ridge query map, 20.24% with a ridge map rewriting
the stored keys and 39.38% with a complete rebuild. This study
reuses its solver for **five** successive changes. The current
query is indirect, the index mixes ages and the budget is eight
candidate addresses. The numerical targets therefore differ.

Freeze [F442](../00442-subword-lifespan/README.md)'s six Bookends
writers. Use the first 8,192 nonoverlapping 16-ID blocks in the F257
training split as paired anchors at each boundary. The next 8,192
are anchor checks only. There were 53 repeated strings in the
checks that also occurred in the fit. Neither 16-ID half of any
report question was present in the fit. The writers may have
seen calibration fragments in training. This is an open study.
No neural weights changed. The closed exam stayed sealed.

Each writer projects a block into 128 FP16 values. Use FP64 for
fitting and ranking. Center the two anchor clouds independently.
Fit from the **newer** coordinates into the **older** ones and
restore the older mean. No archive passage, target, question
or retrieval score enters the fit.

* Shift keeps the identity matrix after centering.
* Orthogonal maps use the product of the left and transposed
  right singular vectors of the cross moment, allowing reflections.
* Ridge uses 1% of the average diagonal of the centered input
  Gram matrix as the penalty on each diagonal entry.
* Chain composes the five adjacent maps in order from G5 back
  to G0. Save the partial composition for each date. Normalize
  only after the requested affine map.
* Direct fits G5 to each older date separately using exactly
  the same anchors. Wrong rolls the target rows by 1,003 times
  the newer date at each adjacent fit to disrupt the pairing.
* Saved keeps each old key untouched and uses G5 queries.
  Refresh rebuilds keys from the frozen root via G5's decoded
  text. Fixed uses G2 for the original text and every query.

The learned score is cosine similarity between the mapped mean
of two projected query pieces and the stored mean of four
projected pieces. Use the date of each candidate to choose its
mapped query. The G5 date uses identity. Each address sees one
score. Rank all 1,024 jointly. Break ties by lower address.
No method uses lexical postings or a text match to score an
address. Neural keys can still encode lexical information.
The lexical-miss subgroup is descriptive only.

## Compare the same stories across all writing dates

[F457](../00457-subword-reindex/README.md) supplies the panel.
Each of two open TinyStories banks has 768 eligible records and
256 shorter distractors. Observe 32 subwords immediately after
the stored 64 and predict the next 32. There is no common run
of four IDs between a query and its own record, or of 16 IDs
between a query and any record. Shorter clues remain.

Rotate dates within each bank as in F457. Every eligible record
is written once by each generation, alongside 127 others of that
date and eligible records of the other five dates. In a deployment
the dates on file are known. The right address, its date and
whether it is available are hidden. For the missing condition
search only the other bank. Missing results use the date of the
excluded source. Shifted hits displace the desired address by one
within the bank.

Read all eight candidates with G5. Among them select the cheapest
prediction of the **observed** 32 by the frozen F258 model, with
earlier rank winning any tie. Exact requires the correct address
and all 64 restored IDs. Apply [F430](../00430-subword-trust/README.md)'s
learned-index high threshold to the difference to second place,
strictly above 21.6313641914 bits using the archived precision.
Use [F437 Soft](../00437-subword-backtest/README.md) on the future.
Give the candidate 75% initial weight if high and 6.25% otherwise.
Recent, which sees only the observed span, gets the balance.
Update the weights causally using each actual new subword.

Use 5,000 paired bootstrap resamples of questions within bank,
seed 4741. Require the point estimate and lower 95% endpoint
for each test. The two repairs passed all four conditions. Both
chains stayed within 0.005 bits of Recent when the source was
absent, but each failed coverage and present gains at multiple
dates. These intervals describe two fixed banks on a single
path through training. They exclude variation from retraining.

## Setup, costs and verification

The G5 positive control retrieved its own projected fragment
8,175 times out of 8,192 among batches of 1,024, above the
99% floor. A displaced address succeeded zero times, below
5%. All 1,536 indirect queries passed the no-anchor-match
test, exceeding 1,500. All six original stored key and packet
arrays matched. The three learned reference rankings, decisions
and prices matched F457 exactly, including 58,236 observed and
9,490 future histories. The G0 coverage references were 1
for Saved, 447 for Refresh and 377 for Fixed. Five CPU tests,
all seven setup groups and both full development suites passed.

Each stored root costs 1,024 bytes and the four projected FP16
keys add 1,024 bytes. Distinguishing six writing dates needs
three more bits or one byte per record in a simple layout.
Five affine maps of 129 by 128 FP64 values cost 660,480 bytes
per method. Keep either adjacent or composed maps to serve.
The audit retains both. Shift could retain only the biases.
Fixed instead preserves 27,735,552 bytes of G2 weights.

Calibration reuses 262,144 bytes of uint16 anchor text across
changes. Each writer produces 2,097,152 bytes of FP16 anchor
outputs. Across five changes projecting with both neighbors
from scratch uses 81,920 fragment projections. Reuse reduces
this to 49,152 distinct generation and fragment pairs. Direct
fitting needs all five older models or 10,485,760 bytes of
older anchor outputs until G5. The held-out checks add 49,152
projections. Refresh instead migrates both banks with 2,048
record decodes, 2,048 encodes and 8,192 fragment projections
per change.

Each mapped query uses five matrix products of 128 by 128
with a vector, 81,920 multiply-adds plus biases. It then
compares 1,024 vectors at width 128. Reading eight candidates
costs eight 95-position language model histories followed by
127 and 63 positions for Soft, 950 in total. Recent alone needs
63. This is a full scan with no speed claim. Offline the shared
cache needed 414,423 distinct observed histories out of
1,474,560 requested and 57,108 future histories out of 184,320,
plus Recent and setup checks.

The shared RTX 4090 reserved up to 287,309,824 bytes. The main
run spent 37.0 seconds on controls, 21.3 on maps and rankings
and 71.8 on pricing and measurement. A fresh process reproduced
all scores and raw arrays. The CPU audit checked polar factors,
ridge equations, composition, rankings, prices, causal weights
using sequence likelihood, subgroups, intervals and decisions.

## Recommendation

Keep a stable independent address where possible. F457's lexical
index saved 0.15796 bits per subword here and [F471](../00471-subword-tags/README.md)
tested smaller alternatives. Neither addresses memories with no
useful shared vocabulary. Before using transformed learned keys,
check both within-date ranking and competition between dates.
A separate test could ask whether keys centered **and scaled**
by their own variation can improve indirect same-date ranking.
Calibrating ranks alone leaves that ranking unchanged.

## Reproduce

Use source `fc3ffb34` and the frozen F257, F258, F354, F396,
F411, F442 and F457 archives. The [driver](../dev/subword_keychain.py)
pins code and input hashes. See [map fitting](../dev/keychain_map.py),
[measurements](../dev/keychain_scores.py) and [audit](../dev/audit474.py).
The [local archive](/home/user/data/research/llm-fundamentals/exp_00474/001_keychain)
includes raw projections, transformed maps, rankings, prices
and decisions. From this directory on GPU 1 in PCI order run

```sh
export OUT="$(mktemp -d)"
make test preflight
# Check setup evidence and lab admission before running
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
