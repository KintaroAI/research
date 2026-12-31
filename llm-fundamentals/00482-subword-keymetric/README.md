# F482 · The oldest model already struggled to find its own passages

**Origin passed. Both metric changes failed the all-G0 and
mixed-date tests.** [Plan](../tasks/00470-subword-keymetric.md)
· [Checks](../tasks/00470-subword-keymetric.json)
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00482/001_keymetric/verified.json)

**The original query encoder found 93 of 1,536 targets in
a bank of its own keys. The newest encoder found 117 using
those same keys. Rebuilding the keys raised this to 447.**
All three numbers count correct addresses among eight offered.
The improvement with rebuilding cannot be explained simply by
recovering a search capability that the original model lost.
The old representation was already weak for this way of
matching a passage to a later observation.

The same G0 encoder and decoder together retrieved and exactly
reproduced just 78 original passages. Giving the later decoder
those addresses raised this to 86. A perfect literal reading
raised it to 93. The three saved 0.01207, 0.01244 and 0.01253
bits per subword respectively. Supplying the actual address,
by contrast, let the final decoder reproduce **1,476** passages
perfectly. Search failed much earlier than reading here.

A second problem appears when mixing all six dates. Using each
original query encoder alongside its matching stored keys let
G0 win **7,135 of 9,216** final selections even though only
1,536 should come from G0. This raised G0 coverage to 318
while the latest date fell from 449 alone to 67 in competition.
Old records can lose because they are difficult to find even
among themselves, or because their scores compete poorly
against other dates. Either effect can hide the other.

Centering both sides after [F474](../00474-subword-keychain/README.md)'s
rotations improved the average mixed gain from 0.04110 to
0.05803 bits, while oldest coverage fell from 274 to 83.
Among G0 alone it stayed at 124. Whitening lowered that to 96.
Both methods failed to preserve 80% of rebuilt coverage and
gain on every date. Keeping five old encoders to fix the
query side is hard to justify on this test.

A stronger use of recalculation time would be to test refreshing
the oldest keys first, while measuring any displacement of
other dates. Where shared vocabulary is acceptable, [F476](../00476-subword-tagtest/README.md)
separately confirmed the small lexical index on new questions.
These results leave other ranking rules and longer gaps open.

## All G0 records

Every row covers 1,536 questions. Offered counts target addresses
among eight. Shifted counts a one-place displacement. Exact
requires selecting the target and recovering all 64 IDs. Wrong high
counts incorrect high weights. Gain is bits saved against Recent.

| Method | Offered | Shifted | Chosen | Exact | Wrong high | Gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Saved | 117 | 15 | 117 | 110 | 79 | 0.01722 |
| Refresh | 447 | 17 | 447 | 425 | 46 | 0.06942 |
| NativeRaw | 93 | 18 | 93 | 86 | 90 | 0.01244 |
| NativeCenter | 97 | 17 | 97 | 91 | 100 | 0.01320 |
| NativeWhite | 123 | 11 | 123 | 118 | 96 | 0.01567 |
| ChainRaw | 124 | 17 | 124 | 115 | 91 | 0.01753 |
| ChainCenter | 124 | 15 | 124 | 115 | 95 | 0.01728 |
| ChainWhite | 96 | 12 | 96 | 93 | 110 | 0.01266 |
| ShiftRaw | 120 | 11 | 120 | 113 | 86 | 0.01704 |
| ShiftCenter | 113 | 15 | 113 | 107 | 87 | 0.01598 |
| ShiftWhite | 63 | 10 | 63 | 61 | 120 | 0.00880 |
| WrongCenter | 8 | 10 | 8 | 6 | 77 | −0.00109 |
| WrongWhite | 10 | 10 | 10 | 10 | 107 | −0.00198 |
| Unchanged | 93 | 18 | 93 | 78 | 91 | 0.01207 |
| Literal | 93 | 18 | 93 | 93 | 88 | 0.01253 |

The last two rows use NativeRaw addresses and change who reads the
packets. Unchanged lets G0 read itself. Literal supplies the
perfect stored text. All other rows use the G5 reader.

## What each date contributes

### Single · Target addresses offered out of 1,536

| Method | G0 | G1 | G2 | G3 | G4 | G5 | Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Saved | 117 | 326 | 378 | 422 | 445 | 449 | 356.2 |
| Refresh | 447 | 449 | 448 | 449 | 449 | 447 | 448.2 |
| NativeRaw | 93 | 325 | 377 | 401 | 413 | 449 | 343.0 |
| NativeCenter | 97 | 324 | 377 | 407 | 432 | 457 | 349.0 |
| NativeWhite | 123 | 228 | 278 | 320 | 347 | 383 | 279.8 |
| ChainRaw | 124 | 338 | 389 | 414 | 437 | 449 | 358.5 |
| ChainCenter | 124 | 338 | 375 | 421 | 443 | 457 | 359.7 |
| ChainWhite | 96 | 232 | 333 | 366 | 388 | 383 | 299.7 |
| ShiftRaw | 120 | 338 | 388 | 423 | 432 | 449 | 358.3 |
| ShiftCenter | 113 | 333 | 374 | 426 | 439 | 457 | 357.0 |
| ShiftWhite | 63 | 172 | 295 | 334 | 367 | 383 | 269.0 |
| WrongCenter | 8 | 22 | 11 | 11 | 12 | 457 | 86.8 |
| WrongWhite | 10 | 15 | 12 | 7 | 12 | 383 | 73.2 |

### Mixed · Target addresses offered out of 1,536

| Method | G0 | G1 | G2 | G3 | G4 | G5 | Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Saved | 1 | 326 | 417 | 458 | 511 | 503 | 369.3 |
| Refresh | 447 | 449 | 448 | 450 | 448 | 448 | 448.3 |
| NativeRaw | 318 | 158 | 111 | 90 | 86 | 67 | 138.3 |
| NativeCenter | 153 | 368 | 354 | 341 | 348 | 362 | 321.0 |
| NativeWhite | 81 | 206 | 282 | 337 | 377 | 440 | 287.2 |
| ChainRaw | 274 | 297 | 281 | 277 | 266 | 242 | 272.8 |
| ChainCenter | 83 | 349 | 398 | 444 | 464 | 473 | 368.5 |
| ChainWhite | 52 | 206 | 355 | 401 | 410 | 410 | 305.7 |
| ShiftRaw | 245 | 328 | 310 | 311 | 293 | 267 | 292.3 |
| ShiftCenter | 64 | 348 | 407 | 448 | 466 | 480 | 368.8 |
| ShiftWhite | 28 | 126 | 296 | 380 | 428 | 433 | 281.8 |
| WrongCenter | 0 | 3 | 1 | 3 | 13 | 861 | 146.8 |
| WrongWhite | 6 | 4 | 3 | 6 | 10 | 677 | 117.7 |

### Single · Bits saved for each future subword when the target is available

| Method | G0 | G1 | G2 | G3 | G4 | G5 | Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Saved | 0.01722 | 0.05316 | 0.05867 | 0.06814 | 0.07087 | 0.06982 | 0.05631 |
| Refresh | 0.06942 | 0.06953 | 0.06944 | 0.06983 | 0.06950 | 0.06956 | 0.06955 |
| NativeRaw | 0.01244 | 0.05232 | 0.05918 | 0.06169 | 0.06628 | 0.06982 | 0.05362 |
| NativeCenter | 0.01320 | 0.05221 | 0.05770 | 0.06334 | 0.06746 | 0.07153 | 0.05424 |
| NativeWhite | 0.01567 | 0.03309 | 0.04343 | 0.04967 | 0.05235 | 0.05964 | 0.04231 |
| ChainRaw | 0.01753 | 0.05365 | 0.06110 | 0.06470 | 0.06930 | 0.06982 | 0.05602 |
| ChainCenter | 0.01728 | 0.05340 | 0.05726 | 0.06519 | 0.06930 | 0.07153 | 0.05566 |
| ChainWhite | 0.01266 | 0.03534 | 0.05338 | 0.05644 | 0.06033 | 0.05964 | 0.04630 |
| ShiftRaw | 0.01704 | 0.05427 | 0.06069 | 0.06611 | 0.06721 | 0.06982 | 0.05586 |
| ShiftCenter | 0.01598 | 0.05242 | 0.05641 | 0.06613 | 0.06957 | 0.07153 | 0.05534 |
| ShiftWhite | 0.00880 | 0.02748 | 0.04692 | 0.05282 | 0.05725 | 0.05964 | 0.04215 |
| WrongCenter | −0.00109 | 0.00099 | −0.00127 | −0.00234 | 0.00146 | 0.07153 | 0.01155 |
| WrongWhite | −0.00198 | −0.00108 | −0.00136 | −0.00194 | −0.00165 | 0.05964 | 0.00860 |

### Mixed · Bits saved for each future subword when the target is available

| Method | G0 | G1 | G2 | G3 | G4 | G5 | Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Saved | −0.00021 | 0.05293 | 0.06566 | 0.07364 | 0.08346 | 0.08127 | 0.05946 |
| Refresh | 0.06965 | 0.06950 | 0.06918 | 0.06996 | 0.06964 | 0.06971 | 0.06961 |
| NativeRaw | 0.05360 | 0.02193 | 0.01447 | 0.01082 | 0.01016 | 0.00766 | 0.01977 |
| NativeCenter | 0.02464 | 0.05895 | 0.05470 | 0.05183 | 0.05430 | 0.05708 | 0.05025 |
| NativeWhite | 0.01139 | 0.03112 | 0.04366 | 0.05223 | 0.05766 | 0.07017 | 0.04437 |
| ChainRaw | 0.04718 | 0.04647 | 0.04157 | 0.03962 | 0.03738 | 0.03439 | 0.04110 |
| ChainCenter | 0.01397 | 0.05710 | 0.06024 | 0.06915 | 0.07317 | 0.07454 | 0.05803 |
| ChainWhite | 0.00938 | 0.03310 | 0.05513 | 0.06215 | 0.06307 | 0.06357 | 0.04773 |
| ShiftRaw | 0.04230 | 0.05082 | 0.04749 | 0.04561 | 0.04244 | 0.03886 | 0.04459 |
| ShiftCenter | 0.01116 | 0.05642 | 0.06195 | 0.06925 | 0.07400 | 0.07647 | 0.05821 |
| ShiftWhite | 0.00521 | 0.01983 | 0.04581 | 0.06015 | 0.06583 | 0.06837 | 0.04420 |
| WrongCenter | −0.00124 | −0.00063 | −0.00059 | −0.00108 | 0.00250 | 0.14307 | 0.02367 |
| WrongWhite | −0.00114 | −0.00127 | −0.00103 | 0.00048 | −0.00052 | 0.11179 | 0.01805 |

## Competition between dates

Writing dates of the final choices in mixed banks, aggregated over
the six assignments. Each date had 1,536 real targets.

| Method | G0 | G1 | G2 | G3 | G4 | G5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Saved | 2 | 1465 | 1878 | 1868 | 2053 | 1950 |
| Refresh | 1541 | 1536 | 1536 | 1531 | 1535 | 1537 |
| NativeRaw | 7135 | 867 | 406 | 319 | 287 | 202 |
| NativeCenter | 1612 | 1942 | 1620 | 1406 | 1326 | 1310 |
| NativeWhite | 541 | 1158 | 1550 | 1780 | 1996 | 2191 |
| ChainRaw | 3799 | 1513 | 1146 | 1045 | 929 | 784 |
| ChainCenter | 608 | 1537 | 1735 | 1772 | 1807 | 1757 |
| ChainWhite | 483 | 1218 | 1745 | 1898 | 1951 | 1921 |
| ShiftRaw | 3047 | 1623 | 1358 | 1194 | 1085 | 909 |
| ShiftCenter | 466 | 1522 | 1771 | 1831 | 1855 | 1771 |
| ShiftWhite | 378 | 860 | 1534 | 1985 | 2226 | 2233 |
| WrongCenter | 19 | 139 | 153 | 371 | 676 | 7858 |
| WrongWhite | 327 | 239 | 252 | 428 | 715 | 7255 |

## When the source is missing

Results averaged over assignments. High gives the fraction
of questions with high initial weight on a wrong record. Hurt
counts any increase in cost. Net uses gains and losses. Gross
counts excess cost only, divided by all evaluated future subwords.

| Single | High | Hurt | Net gain | Gross harm | Worst per question |
| --- | ---: | ---: | ---: | ---: | ---: |
| Saved | 4.65% | 85.96% | 0.00037 | 0.00425 | 2.00000 |
| Refresh | 4.82% | 86.05% | 0.00054 | 0.00435 | 2.00000 |
| NativeRaw | 4.89% | 86.00% | 0.00010 | 0.00442 | 2.00000 |
| NativeCenter | 4.93% | 85.87% | 0.00027 | 0.00444 | 2.00000 |
| NativeWhite | 5.78% | 86.41% | −0.00016 | 0.00464 | 2.00000 |
| ChainRaw | 4.57% | 86.05% | 0.00024 | 0.00427 | 2.00000 |
| ChainCenter | 4.62% | 86.05% | 0.00014 | 0.00428 | 2.00000 |
| ChainWhite | 5.76% | 86.47% | −0.00037 | 0.00469 | 2.00000 |
| ShiftRaw | 4.63% | 85.74% | 0.00017 | 0.00431 | 2.00000 |
| ShiftCenter | 4.52% | 85.81% | 0.00025 | 0.00424 | 2.00000 |
| ShiftWhite | 6.10% | 86.90% | −0.00085 | 0.00487 | 2.00000 |
| WrongCenter | 5.14% | 90.99% | −0.00223 | 0.00493 | 2.00000 |
| WrongWhite | 7.06% | 89.62% | −0.00226 | 0.00557 | 2.00000 |

| Mixed | High | Hurt | Net gain | Gross harm | Worst per question |
| --- | ---: | ---: | ---: | ---: | ---: |
| Saved | 4.69% | 85.58% | 0.00040 | 0.00428 | 2.00000 |
| Refresh | 4.81% | 86.05% | 0.00054 | 0.00434 | 2.00000 |
| NativeRaw | 6.45% | 87.79% | −0.00143 | 0.00510 | 2.00000 |
| NativeCenter | 5.20% | 85.74% | 0.00029 | 0.00450 | 2.00000 |
| NativeWhite | 5.69% | 86.04% | 0.00023 | 0.00456 | 2.00000 |
| ChainRaw | 5.38% | 86.52% | −0.00004 | 0.00468 | 2.00000 |
| ChainCenter | 4.70% | 85.54% | 0.00040 | 0.00432 | 2.00000 |
| ChainWhite | 5.81% | 86.33% | −0.00003 | 0.00461 | 2.00000 |
| ShiftRaw | 5.31% | 86.27% | −0.00002 | 0.00457 | 2.00000 |
| ShiftCenter | 4.61% | 85.47% | 0.00034 | 0.00429 | 2.00000 |
| ShiftWhite | 6.12% | 86.22% | 0.00001 | 0.00470 | 2.00000 |
| WrongCenter | 5.92% | 87.00% | −0.00122 | 0.00491 | 2.00000 |
| WrongWhite | 6.53% | 87.64% | −0.00099 | 0.00512 | 2.00000 |

## Registered contrasts

Origin compares all-G0 rankings. Refresh exceeded Saved by
+21.48 [+19.27, +23.89] points. The midpoint of those two coverages
minus NativeRaw was +12.30 [+10.84, +13.77] points. The hypothesis
requires both margins above zero, including lower endpoints.

The metric tests also use all-G0. Coverage differences use
percentage points. Saving differences use bits per subword.
The final two rows are descriptive comparisons against changing
only the mean before applying the same metric.

| Measure | ChainCenter | ChainWhite |
| --- | ---: | ---: |
| Coverage above ChainRaw | +0.00 [−0.65, +0.65] | −1.82 [−3.52, −0.20] |
| Savings above ChainRaw | −0.00025 [−0.00241, +0.00193] | −0.00488 [−0.01076, +0.00105] |
| Coverage above wrong pairing | +7.55 [+6.18, +8.92] | +5.60 [+4.30, +6.90] |
| Coverage above Shift | +0.72 [−0.33, +1.76] | +2.15 [+0.98, +3.32] |
| Savings above Shift | +0.00130 [−0.00192, +0.00455] | +0.00386 [−0.00038, +0.00839] |

Mixed-date balance requires coverage and gain margins of at
least zero, measured against 80% of Refresh for that date.
Missing-source savings must reach at least −0.005.

| Method and date | Coverage margin | Gain margin | Missing savings |
| --- | ---: | ---: | ---: |
| ChainCenter G0 | −17.88 [−19.74, −16.05] | −0.04175 [−0.04804, −0.03560] | +0.00039 [−0.00086, +0.00163] |
| ChainCenter G1 | −0.66 [−2.20, +0.96] | +0.00151 [−0.00441, +0.00757] | +0.00027 [−0.00096, +0.00156] |
| ChainCenter G2 | +2.58 [+1.24, +3.96] | +0.00490 [−0.00024, +0.01003] | −0.00016 [−0.00131, +0.00105] |
| ChainCenter G3 | +5.47 [+4.17, +6.77] | +0.01319 [+0.00816, +0.01839] | +0.00089 [−0.00047, +0.00233] |
| ChainCenter G4 | +6.87 [+5.69, +8.07] | +0.01746 [+0.01317, +0.02182] | +0.00031 [−0.00100, +0.00173] |
| ChainCenter G5 | +7.46 [+6.31, +8.65] | +0.01877 [+0.01523, +0.02269] | +0.00071 [−0.00061, +0.00213] |
| ChainWhite G0 | −19.90 [−21.94, −17.97] | −0.04635 [−0.05312, −0.03962] | −0.00030 [−0.00141, +0.00089] |
| ChainWhite G1 | −9.97 [−12.06, −7.88] | −0.02250 [−0.02958, −0.01511] | +0.00033 [−0.00073, +0.00146] |
| ChainWhite G2 | −0.22 [−2.37, +2.02] | −0.00021 [−0.00801, +0.00755] | −0.00037 [−0.00190, +0.00130] |
| ChainWhite G3 | +2.67 [+0.47, +4.94] | +0.00618 [−0.00160, +0.01397] | +0.00027 [−0.00126, +0.00194] |
| ChainWhite G4 | +3.36 [+1.13, +5.56] | +0.00736 [−0.00029, +0.01507] | −0.00002 [−0.00135, +0.00144] |
| ChainWhite G5 | +3.36 [+1.12, +5.61] | +0.00780 [+0.00042, +0.01552] | −0.00007 [−0.00137, +0.00135] |

## What changed

Use [F474](../00474-subword-keychain/README.md)'s exact two
TinyStories banks and six Bookends generations. A question
provides the **next** 32 subwords after a 64-subword passage.
The address must be found without seeing the record label,
its age or the next 32 words to be predicted. There is no
shared run of four IDs with the right source, or 16 with any
source. Learned features can still encode shorter phrases.

Each bank holds 768 targets and 256 shorter distractors. Try
both of these deployments with every question.

* **Single** stores every record at one date. Rotate through
  G0 to G5. The all-G0 result measures whether the oldest keys
  can rank a related observation among their actual peers.
* **Mixed** stores each target at date `(i + r) % 6` in rotation
  r, cycling distractor dates separately. Every question gets
  every target date here too. A scored record's own writing date
  is available. All scores compete together for eight places.

For each deployment also search the other bank, where the source
is absent. Its age in the tables refers to the omitted source.
The shifted control asks how often moving the correct address
one position within its bank would still hit the top eight.

### Query and key

Average the projected 16-ID parts of the query and record
separately, two parts for the query and four for the record.
Use 128 FP16 values per piece, with averaging, transformations
and cosine computed in FP64. Search all 1,024 records, breaking
ties by lower address. Every query scores each record once.

* Native runs the observation through the exact writer that
  produced each compared key. Mixed Native needs all six writers.
* Saved uses the same G5 query for every old key. Refresh uses
  G5 on both sides after decoding the stored text with G5 and
  recomputing the key.
* Chain maps the G5 query vector through the adjacent orthogonal
  changes of coordinates from F474. Each map aligns newer paired
  fragments to older ones after centering, then restores the
  older mean. The Wrong control rolls the target pairings.
  Shift only translates the mean.

Use the first 8,192 nonoverlapping 16-ID fragments of F257's
training stream for calibration, exactly as in F474. No query,
candidate passage, label or search result enters the fit. The
two halves of every report query were absent from those anchors.
No neural weights changed. The closed exam stayed sealed.

Raw compares the resulting vectors directly. Center subtracts
the mean anchor projection of the record's writing date from
**both** vectors. White also rescales both vectors using that
date's anchor variation. For population covariance C, form
`C + 0.01 × trace(C) / 128 × I` and multiply the centered vectors
by its symmetric inverse square root. This discounts differences
in directions where anchor projections vary the most. It changes
which record can win **within** a date, unlike adjusting the
scale of all scores for that date by a single positive factor.

### Payload and prediction

For every main row G5 reads the original stored packets.
For the NativeRaw all-G0 list also compare G0 reading its own
packets and a perfect literal copy. Both keep exactly the same
eight candidate addresses as G5. Given each reading, price
the observed 32 subwords with F258. Prefer the lowest total
cost, with earlier rank on a tie. A lead above the frozen
[F430](../00430-subword-trust/README.md) learned cutoff of
21.6313641914 bits gives the winner 75% initial weight.
Otherwise give it 6.25%. The Recent predictor using only the
visible words gets the balance. Update both weights using
actual future words only as they occur, following
[F437 Soft](../00437-subword-backtest/README.md).

The paired 95% intervals use 5,000 percentile resamples
of questions within bank, seed 4821. Keep methods, dates,
availability and deployments paired. Require the point and
adverse endpoint on all conditions of each test. The intervals
describe these questions in fixed banks with one training path.

## Qualification and cost

With the correct all-G0 address, G0 itself decoded 715 and 714
of the 768 eligible records in the two banks. The final G5
reader decoded 740 and 736, both over the 85% floor. Literal
copies were exact. Their direct savings were 0.28627 and
0.28031 bits over Recent and 0.69504 and 0.69890 over a
one-place displacement, clearing 0.10 and 0.20 respectively.

The same six key and packet arrays, paired anchors, G2 and G5
queries and all G5 readings matched F474. Swapping query halves
exchanged their projections. Later word perturbations left
earlier prices unchanged. The four shared rankings reproduced
both the single and mixed lists. Mixed candidate and winner
prices matched exactly across 132,834 distinct observed
histories and 18,136 future histories. Synthetic translations,
rotations and low-rank directions passed the centering and
regularized covariance checks. Five CPU tests and seven setup
groups passed.

* The stored root takes 1,024 bytes. The four FP16 key parts
  take another 1,024. The writing date for mixed banks needs
  three bits, or a byte in a simple layout. A precomputed FP64
  direction in 128 dimensions also needs 1,024 bytes, replacing
  the raw key if the metric will remain fixed.
* Each tree plus key projection here has 27,735,552 FP32 bytes.
  Single Native uses one version for queries, plus the G5 reader
  for its main payload. Mixed Native runs six encoders and needs
  **138,677,760 bytes** for the five earlier versions at this
  granularity in addition to G5. The no-change G0 control uses
  only G0 for both roles. The F258 language model is shared.
* Chain uses five 129 by 128 FP64 affine maps, 660,480 bytes.
  Maintaining six anchor means adds 6,144 bytes. Six dense
  whitening matrices add 786,432. Calibration uses the same
  49,152 projections as F474 across six dates, with covariance
  estimation and a 128-dimensional eigendecomposition per date
  for White. Shift needs means without any fitted rotations.
* Whitening every key for one mixed deployment adds one
  128 by 128 matrix-vector product per record. It can be done
  when constructing the index or paid again at query time.
  After that, scoring a mapped query takes five such products
  for rotations, up to six more for whitening and 1,024 dot
  products of width 128. Refresh instead decodes and re-encodes
  2,048 passages and projects 8,192 pieces across both banks for
  each model change.
* Read eight passages, price eight 95-position histories,
  then price 127 and 63 positions for Soft. This uses 950
  language model positions per question against 63 for Recent.
  Full scans and extra histories mean these results concern
  quality only.

The offline price cache used exact decoded records and question
identity. It priced 587,066 distinct observed histories out of
3,883,008 requested and 92,549 future histories out of 485,376.
Recent, direct controls and preflight checks were additional.
With a shared RTX 4090 the main run took 88.0 seconds for controls,
31.9 for rankings and 105.2 for pricing. Peak reservation was
295,698,432 bytes.

A fresh process reproduced the arrays and scores exactly. The
CPU audit independently checked whitening, same-date and mixed
rankings, date assignments, decoding choices, likelihood ratios,
harm, bootstrap intervals and all five decisions. Both full
development suites passed.

## Reproduce

Use source `d355ca75`, GPU 1 in PCI order and frozen F257, F258,
F354, F396, F411, F442, F457 and F474 archives. See the
[driver](../dev/subword_keymetric.py), [rankings](../dev/keymetric_rank.py),
[measurements](../dev/keymetric_score.py), [decisions](../dev/keymetric_tests.py)
and [CPU audit](../dev/audit482.py). The
[local archive](/home/user/data/research/llm-fundamentals/exp_00482/001_keymetric)
includes original queries and keys, maps, rankings, readouts,
prices and decisions. From this directory run

```sh
export OUT="$(mktemp -d)"
make test preflight
# Check the setup evidence and lab admission before running
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
