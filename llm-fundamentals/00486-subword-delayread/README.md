# F486 · A useful memory can lose the competition after an interruption

**All eight tests replicated.** [Plan](../tasks/00474-subword-delayread.md) ·
[Checks](../tasks/00474-subword-delayread.json) ·
[Verified scores](/home/user/data/research/llm-fundamentals/exp_00486/001_delayread/verified.json)

Giving the reader the right old passage still saved **0.206 and
0.207 bits per future subword** on two separate panels after
hiding 96 intervening subwords. Searching for that same passage
and deciding whether to trust it cost most of this gain. Every
reader, record and threshold stayed fixed.

* With adjacent text, the true passage won **3,499 of 3,499**
  times it reached the eight candidates. After 96 hidden
  subwords, it won **2,328 of 3,150** times. Each panel lost
  about six percentage points of coverage and 25 to 27 points
  of accuracy once offered. Even forcing the correct record
  onto each list left choice accuracy at 67% and 65%.
* The strict rule, Selective, used 3,126 correct winners
  immediately and only **298 of 2,328** after the longer gap.
  It still passed the planned tests for a positive gain and
  low missing-source risk. Its savings fell from 0.104 and
  0.101 to just **0.009 on both panels**. The tests specified
  a positive floor with uncertainty. They did not require
  retaining most of the benefit.
* The more permissive rule, Soft, saved **0.059 and 0.057**
  after the longer gap. Forcing the true passage onto each
  list raised that to 0.111 and 0.105. When the passage was
  absent, Soft made 5,327 of 6,144 forecasts more expensive
  than using recent text alone. Selective did so on 49.
  The average loss across all missing questions stayed small
  under either rule.

Interruptions expose two weaknesses worth testing separately.
First, a passage that explains an immediate continuation can
lose to an unrelated passage on a later span from its own
story. Second, a large lead over the next passage is rare
even when the winner is right. Compare the evidence across the
individual observed subwords at matched missing-source risk.
This is a proposed test. Changing gaps also changes which words
are being predicted, and all texts here come from TinyStories.

## Where the correct address dropped out

The last four columns divide 3,072 questions into mutually
exclusive outcomes. Selective skips the winning record when it
does not have a large enough lead. Permission to use the right
record still does not guarantee a gain on that question.

| Panel | Gap | Missing from eight | Offered but lost | Chosen but skipped | Chosen and used |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 0 | 1305 | 0 | 179 | 1588 |
| A | 32 | 1427 | 364 | 1086 | 195 |
| A | 96 | 1486 | 401 | 1028 | 157 |
| B | 0 | 1340 | 0 | 194 | 1538 |
| B | 32 | 1481 | 358 | 1027 | 206 |
| B | 96 | 1508 | 421 | 1002 | 141 |

## Keep the same old record

Freeze [F476](../00476-subword-tagtest/README.md)'s retrieval
method, the six [F442 Bookends](../00442-subword-lifespan/README.md)
writers, the final G5 decoder and F258 language model. Each panel
has four banks of 1,024 records. Every bank has 768 targets and
256 shorter distractors. Assign G0 through G5 cyclically over
the targets before address permutation. Cycle through distractor
dates separately in address order. There is one mixed assignment.
The archive is unchanged across interruptions.

| Gap | Stored | Observed | Predict |
|---:|---:|---:|---:|
| 0 | 0–63 | 64–95 | 96–127 |
| 32 | 0–63 | 96–127 | 128–159 |
| 96 | 0–63 | 160–191 | 192–223 |

The three tests share a story and source. Subwords 96–127 are
targets in the first and observations in the second. Run them
independently with no state or updates crossing conditions. No
observation shares a four-ID sequence with its source, or a
16-ID run with any source in the new panels. Names and shorter
phrases remain possible. Distance moves the query and future to
different parts of the story. Even a paired difference cannot
isolate only the number of intervening positions.

### Separate the opportunities to fail

* **Offer** eight addresses from 1,024. Use the eight rarest
  distinct ASCII-letter-bearing subword IDs of each original
  source. F471's fixed training frequency table orders the IDs.
  Add a rarity weight for each shared ID with the visible text,
  resolving equal scores by lower address. Use no future words.
  For missing-source questions exchange banks 0 and 1, and
  banks 2 and 3. They have disjoint records.
* **Choose** the passage that makes F258's prediction of the
  32 visible subwords cheapest, with earlier rank first on ties.
  Inject adds the true passage in position eight only if omitted
  and reruns that choice. This intervention and the supplied
  address deliberately use the answer during evaluation.
* **Decide when to use it.** Use the lead in bits of the best
  observed price over second. Keep [F483](../00483-subword-silence/README.md)'s
  two frozen rules and archived thresholds at full precision.
  Soft starts the winner at 75% if the lead strictly exceeds
  24.3860 bits, else 6.25%. Selective starts at 75% above 37.2937
  bits and zero otherwise. Give remaining weight to Recent, the
  forecast from the observed 32 alone. Update both weights
  causally from each realized future wordpiece after pricing it.
* **Supply the address.** Price the true G5 reading directly,
  always using it or starting it at 75% alongside Recent.
  Compare to the same two policies using the next address
  within the bank. Also score an unblended copy of the original
  source. No condition inserts hidden words or a gap marker.

Each search prices eight 95-position histories for choosing
and 63 positions for Recent, plus 127 for the winner whenever
its initial weight is positive. A supplied address skips those
first 760 positions. The counts describe logical prediction
work. Offline the entire set of prices is retained so policies
can be compared on identical words. Ranking uses a full bank
scan. Reading exact roots and constructing the index cost more.
The 16-byte Rare8 tag list sits alongside a 1,024-byte root and
one shared 40 KB table. No end-to-end speedup is claimed.

## From finding a candidate to choosing it

Each row has 3,072 questions. Offered counts the true record
among eight. Chosen counts winners at the correct address.
Exact adds full recovery of the 64 stored IDs. Inject guarantees
a place among the eight. Shifted asks how often an address one
place away from the target appeared on a natural list.

| Panel | Gap | Offered | Shifted | Chosen | Chosen if offered | Exact | Inject chosen | Inject rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0 | 1767 | 23 | 1767 | 100.00% | 1668 | 3070 | 99.93% |
| A | 32 | 1645 | 30 | 1281 | 77.87% | 1203 | 2191 | 71.32% |
| A | 96 | 1586 | 15 | 1185 | 74.72% | 1117 | 2066 | 67.25% |
| B | 0 | 1732 | 19 | 1732 | 100.00% | 1630 | 3069 | 99.90% |
| B | 32 | 1591 | 21 | 1233 | 77.50% | 1154 | 2155 | 70.15% |
| B | 96 | 1564 | 27 | 1143 | 73.08% | 1078 | 2000 | 65.10% |

Paired changes in percentage points with 95% intervals. The last
column counts how much Inject accuracy fell from gap zero.

| Panel | Gap | Offer change | Chosen if offered change | Inject loss |
| --- | ---: | ---: | ---: | ---: |
| A | 32 | −3.97 [−6.09, −1.92] | −22.13 [−24.16, −20.19] | +28.61 [+27.02, +30.27] |
| A | 96 | −5.89 [−7.98, −3.84] | −25.28 [−27.45, −23.15] | +32.68 [+31.05, +34.41] |
| B | 32 | −4.59 [−6.77, −2.47] | −22.50 [−24.59, −20.42] | +29.75 [+28.12, +31.35] |
| B | 96 | −5.47 [−7.52, −3.42] | −26.92 [−29.15, −24.74] | +34.80 [+33.17, +36.49] |

## When the right passage is supplied

Recent is the baseline cost in bits per future subword. Every
other column gives savings relative to Recent. Direct forces the
true G5 decoding. Wrong forces a displaced address. Blends start
the supplied address at 75%. Literal uses the perfect source.

| Panel | Gap | Recent | Direct | Wrong | Literal | Direct blend | Wrong blend |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0 | 2.68068 | 0.23050 | −0.42450 | 0.23094 | 0.22483 | −0.05168 |
| A | 32 | 2.76394 | 0.20972 | −0.45417 | 0.21030 | 0.21117 | −0.05297 |
| A | 96 | 2.83813 | 0.19640 | −0.51541 | 0.19744 | 0.20609 | −0.05387 |
| B | 0 | 2.65546 | 0.22530 | −0.42745 | 0.22591 | 0.22054 | −0.05187 |
| B | 32 | 2.73807 | 0.19692 | −0.43679 | 0.19748 | 0.19984 | −0.05158 |
| B | 96 | 2.84175 | 0.19620 | −0.52134 | 0.19683 | 0.20659 | −0.05463 |

| Panel | Gap | Direct gain | Direct blend gain | Direct blend above Wrong blend |
| --- | ---: | ---: | ---: | ---: |
| A | 32 | +0.20972 [+0.20051, +0.21845] | +0.21117 [+0.20269, +0.21926] | +0.26414 [+0.25555, +0.27228] |
| A | 96 | +0.19640 [+0.18671, +0.20598] | +0.20609 [+0.19752, +0.21453] | +0.25995 [+0.25143, +0.26842] |
| B | 32 | +0.19692 [+0.18808, +0.20551] | +0.19984 [+0.19174, +0.20775] | +0.25142 [+0.24330, +0.25943] |
| B | 96 | +0.19620 [+0.18658, +0.20615] | +0.20659 [+0.19814, +0.21537] | +0.26122 [+0.25273, +0.27004] |

## With retrieval and reranking

Compare the policies on the same costs. High counts initial
75% weights. Wrong high is the subset of those on a different
record. Hurt counts questions costing more than Recent. Gross
counts only excess bits, divided by all future subwords. Worst
uses bits per full 32-subword sequence. Positions are average
logical language model work per question.

### Source present

| Panel | Gap | Method | Gain | High | Wrong high | Hurt | Gross | Worst | Positions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0 | Soft | 0.11708 | 1822 | 85 | 1316 | 0.00438 | 2.00000 | 950.0 |
| A | 0 | Selective | 0.10443 | 1602 | 14 | 209 | 0.00227 | 1.99947 | 889.2 |
| A | 32 | Soft | 0.06524 | 619 | 108 | 1759 | 0.00399 | 2.00000 | 950.0 |
| A | 32 | Selective | 0.01289 | 212 | 17 | 43 | 0.00055 | 1.99947 | 831.8 |
| A | 96 | Soft | 0.05906 | 539 | 118 | 1918 | 0.00450 | 2.00000 | 950.0 |
| A | 96 | Selective | 0.00901 | 173 | 16 | 46 | 0.00067 | 2.00000 | 830.2 |
| B | 0 | Soft | 0.11523 | 1790 | 96 | 1366 | 0.00459 | 2.00000 | 950.0 |
| B | 0 | Selective | 0.10125 | 1556 | 18 | 217 | 0.00242 | 1.99991 | 887.3 |
| B | 32 | Soft | 0.05852 | 588 | 123 | 1800 | 0.00433 | 2.00000 | 950.0 |
| B | 32 | Selective | 0.01116 | 228 | 22 | 63 | 0.00080 | 1.99899 | 832.4 |
| B | 96 | Soft | 0.05740 | 517 | 121 | 1954 | 0.00431 | 2.00000 | 950.0 |
| B | 96 | Selective | 0.00904 | 162 | 21 | 44 | 0.00062 | 1.99988 | 829.7 |

### Source missing

| Panel | Gap | Method | Gain | High | Wrong high | Hurt | Gross | Worst | Positions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0 | Soft | 0.00120 | 222 | 222 | 2564 | 0.00492 | 2.00000 | 950.0 |
| A | 0 | Selective | −0.00005 | 28 | 28 | 20 | 0.00032 | 2.00000 | 824.2 |
| A | 32 | Soft | 0.00120 | 184 | 184 | 2602 | 0.00463 | 2.00000 | 950.0 |
| A | 32 | Selective | −0.00004 | 25 | 25 | 19 | 0.00034 | 2.00000 | 824.0 |
| A | 96 | Soft | −0.00024 | 195 | 195 | 2676 | 0.00508 | 2.00000 | 950.0 |
| A | 96 | Selective | −0.00046 | 30 | 30 | 28 | 0.00048 | 2.00000 | 824.2 |
| B | 0 | Soft | 0.00052 | 214 | 214 | 2582 | 0.00501 | 2.00000 | 950.0 |
| B | 0 | Selective | −0.00018 | 33 | 33 | 25 | 0.00043 | 2.00000 | 824.4 |
| B | 32 | Soft | 0.00092 | 207 | 207 | 2606 | 0.00496 | 2.00000 | 950.0 |
| B | 32 | Selective | −0.00012 | 28 | 28 | 21 | 0.00038 | 1.99997 | 824.2 |
| B | 96 | Soft | 0.00042 | 200 | 200 | 2651 | 0.00508 | 2.00000 | 950.0 |
| B | 96 | Selective | −0.00005 | 28 | 28 | 21 | 0.00037 | 1.99998 | 824.2 |

### True passage guaranteed among the eight

| Panel | Gap | Method | Gain | High | Wrong high | Hurt | Gross | Worst | Positions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0 | Soft | 0.22168 | 2953 | 0 | 375 | 0.00379 | 1.99934 | 950.0 |
| A | 0 | Selective | 0.18475 | 2585 | 0 | 307 | 0.00326 | 1.99908 | 929.9 |
| A | 32 | Soft | 0.11805 | 772 | 26 | 1127 | 0.00269 | 1.99999 | 950.0 |
| A | 32 | Selective | 0.01935 | 285 | 3 | 46 | 0.00054 | 1.99947 | 834.8 |
| A | 96 | Soft | 0.11122 | 692 | 49 | 1314 | 0.00341 | 2.00000 | 950.0 |
| A | 96 | Selective | 0.01536 | 237 | 4 | 49 | 0.00069 | 1.99810 | 832.8 |
| B | 0 | Soft | 0.21716 | 2957 | 0 | 388 | 0.00418 | 1.99992 | 950.0 |
| B | 0 | Selective | 0.17825 | 2566 | 0 | 337 | 0.00375 | 1.99992 | 929.1 |
| B | 32 | Soft | 0.10674 | 745 | 32 | 1185 | 0.00303 | 2.00000 | 950.0 |
| B | 32 | Selective | 0.01633 | 286 | 3 | 63 | 0.00072 | 1.99777 | 834.8 |
| B | 96 | Soft | 0.10506 | 647 | 28 | 1374 | 0.00296 | 2.00000 | 950.0 |
| B | 96 | Selective | 0.01491 | 224 | 5 | 50 | 0.00068 | 1.99988 | 832.3 |

### Paired gains and missing risks

| Panel | Gap | Method | Present gain | Missing gain | Present above missing | Inject above present |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 32 | Soft | +0.06524 [+0.06000, +0.07049] | +0.00120 [+0.00012, +0.00239] | +0.06403 [+0.05878, +0.06934] | +0.05281 [+0.04772, +0.05783] |
| A | 32 | Selective | +0.01289 [+0.01054, +0.01536] | −0.00004 [−0.00038, +0.00044] | +0.01293 [+0.01060, +0.01538] | +0.00646 [+0.00462, +0.00857] |
| A | 96 | Soft | +0.05906 [+0.05382, +0.06429] | −0.00024 [−0.00123, +0.00081] | +0.05930 [+0.05400, +0.06463] | +0.05215 [+0.04706, +0.05718] |
| A | 96 | Selective | +0.00901 [+0.00694, +0.01122] | −0.00046 [−0.00067, −0.00028] | +0.00947 [+0.00738, +0.01168] | +0.00635 [+0.00449, +0.00841] |
| B | 32 | Soft | +0.05852 [+0.05361, +0.06369] | +0.00092 [−0.00015, +0.00202] | +0.05760 [+0.05272, +0.06276] | +0.04822 [+0.04368, +0.05305] |
| B | 32 | Selective | +0.01116 [+0.00876, +0.01390] | −0.00012 [−0.00040, +0.00019] | +0.01128 [+0.00885, +0.01404] | +0.00517 [+0.00356, +0.00697] |
| B | 96 | Soft | +0.05740 [+0.05235, +0.06288] | +0.00042 [−0.00072, +0.00161] | +0.05698 [+0.05188, +0.06252] | +0.04766 [+0.04282, +0.05252] |
| B | 96 | Selective | +0.00904 [+0.00675, +0.01161] | −0.00005 [−0.00036, +0.00035] | +0.00909 [+0.00678, +0.01171] | +0.00587 [+0.00406, +0.00783] |

High weights and harm on missing cases in percent for Selective.

| Panel | Gap | High | Hurt |
| --- | ---: | ---: | ---: |
| A | 32 | +0.81 [+0.52, +1.14] | +0.62 [+0.36, +0.91] |
| A | 96 | +0.98 [+0.65, +1.33] | +0.91 [+0.59, +1.27] |
| B | 32 | +0.91 [+0.59, +1.27] | +0.68 [+0.39, +1.01] |
| B | 96 | +0.91 [+0.59, +1.27] | +0.68 [+0.42, +0.98] |

## Registered decisions

Choice asks whether accuracy fell from gap zero with the real
address always among eight. Supplied asks whether putting 75%
initial weight on the correct passage saved bits over Recent and
the displaced blend. Each retrieval rule must save bits over
both Recent and its own missing condition, with missing mean
penalty at most 0.002. Selective also requires at most 3% high
weights and 3% harm among missing questions.

| Gap | Question | A | B | Both |
| --- | ---: | ---: | ---: | ---: |
| 32 | Choice | success | success | success |
| 32 | Supplied | success | success | success |
| 32 | Soft | success | success | success |
| 32 | Selective | success | success | success |
| 96 | Choice | success | success | success |
| 96 | Supplied | success | success | success |
| 96 | Soft | success | success | success |
| 96 | Selective | success | success | success |

## Qualification

Full counts 1,024 records. Eligible counts 768. Each date
has 128 target records. Coverage and control savings are for
gap zero. The last two columns use the supplied address.

| Bank | Full | Eligible | G0–G5 | Offered | Shifted | Above Recent | Above displaced |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A0 | 975 | 730 | 119, 121, 121, 124, 122, 123 | 428 | 4 | 0.22165 | 0.65400 |
| A1 | 978 | 727 | 119, 120, 118, 126, 125, 119 | 433 | 8 | 0.24730 | 0.66760 |
| A2 | 976 | 725 | 124, 121, 113, 125, 124, 118 | 463 | 6 | 0.22215 | 0.64575 |
| A3 | 972 | 724 | 118, 122, 119, 119, 123, 123 | 443 | 5 | 0.23091 | 0.65266 |
| B0 | 970 | 718 | 119, 116, 121, 121, 122, 119 | 430 | 3 | 0.21734 | 0.62989 |
| B1 | 972 | 724 | 122, 124, 115, 118, 124, 121 | 414 | 2 | 0.23344 | 0.65759 |
| B2 | 982 | 732 | 122, 119, 123, 123, 123, 122 | 451 | 7 | 0.22324 | 0.66289 |
| B3 | 972 | 726 | 119, 120, 121, 121, 121, 124 | 437 | 7 | 0.22717 | 0.66062 |

All eight banks cleared the 85% exact floors on full and
eligible records and the 80% floor for each date. Immediate
retrieval exceeded 40% coverage with below 5% displaced.
Supplying the correct address beat Recent by at least 0.10
and the shifted address by at least 0.20 bits per subword.

The first admission stopped before any main comparison.
The setup stored F486's digest as `protocol` and retained
F483's digest under `spec_sha256`. Moving F483's digest to
`parent_plan` and F486's to `spec_sha256` fixed the metadata.
The stopped preflight, admission and setup are archived with
`inherited-digest` in their filenames. The panel, checks and
thresholds stayed fixed.

Reproducing all F476 Rare8 lists, choices and F483 gains
confirmed 1,969 offers and selections and 201 versus 31 high
missing weights. The model repriced reversed samples of
both conditions exactly. Later word changes preserved earlier
prices. Ties, displaced pointers, injection with and without
a hit, strict thresholds, sequence loss bounds and zero
starting weights were checked separately.

### Independent open story selection

Use shard data38 for A and data37 for B. Each starts with
100,000 stories. Earlier selection programs had scanned both.
Exclude chosen documents in F228, F235, F242, F325 including
filler, and F329. Exclude canonical matches with every other
open shard, including all of F146 training, validation and
the F476 suffix. There were 4,668,711 excluded canonical
identities. Skip empty stories and deduplicate within and
between panels. Canonical here means casefolding and whitespace
normalization. The surviving source counts were 99,491 and
99,453. These are open checks. Data01 and the closed exam
remained sealed.

Strip and tokenize each story separately, checking exact byte
and text round trips. Choose a single uniform 224-ID window
for each story long enough. Requiring no four-ID overlap
between source and query at any gap excluded 6,204 and 6,168
windows, leaving 6,555 and 6,525. Distractors come from the
first 64 IDs of shorter stories of length 64 to 127. There
were 6,638 and 6,677 possible distractors.

Shuffle using panel seeds 4861 and 4862. Reserve 4,096 targets
and 1,536 distractors per panel for full training-stream checks.
Remove matches of an entire 64-ID source or any of the five
following 32-ID chunks. This excluded six and seven target
windows and no distractors. Requiring unique sources and
observations, excluding any observation previously used in
F476 and rejecting any 16-ID query fragment found in any new
source skipped a further three and sixteen proposed targets and
zero and two proposed distractors. Each panel filled all 4,096
places. Use allocation seeds 4863 and 4864.

Bootstrap questions 5,000 times within each bank, using seeds
4865 and 4866 separately. Keep all three distances and every
availability condition together. Recompute conditional selection
as a ratio on each draw. Require the point and adverse endpoint
of each individual percentile 95% interval. The two panels have
separate stories but share a domain and training path.

## Work and verification

Across both panels the three gaps make 18,432 questions.
For the three search conditions the model would price 442,368
observed spans and 55,296 winner continuations if evaluated
separately. The offline comparison priced 303,459 and 43,202
respectively. Reuse required the same question and all 64
decoded IDs within one panel and gap. Each question additionally
priced Recent and three supplied passages. Counts omit setup
and deliberate checks of repeated prices.

On the shared RTX 4090 the main process recorded 28.6 seconds
for setup and 71.4 for scoring, with 327,155,712 bytes of peak
allocated device memory. CPU selection was separate. No training
or calibration took place.

A fresh process rebuilt selection, model readings, choices,
per-wordpiece prices and scores. The verified and main JSON files
matched byte for byte. The independent CPU audit checked the
exclusions and training-stream matches, reconstructed candidate
scores and choices and checked causal savings from the likelihood
of the full sequence. It also checked the harm counts and paired
intervals. All five targeted tests and both runs of the full
development suite passed.

## Reproduce

Use source `587728b0` plus the metadata fix `b3846fdd`.
Provide F228, F235, F242, F257, F258, F325, F329, F354,
F396, F411, F442, F457, F471, F476 and F483 in DATA, the F146
cache and open TinyStories files. See [driver](../dev/subword_delayread.py),
[panel selection](../dev/delayread_data.py), [scoring](../dev/delayread_score.py),
[uncertainty](../dev/delayread_test.py), [panel audit](../dev/audit486_data.py)
and [cost audit](../dev/audit486.py). Use GPU 1 in PCI order.
From this directory run

```sh
export CACHE="$(mktemp -d)"
../dev/venv/bin/python ../dev/story_corpus.py "$CACHE"
export OUT="$(mktemp -d)"
make test reserve preflight
# Check setup evidence and lab admission before running
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
