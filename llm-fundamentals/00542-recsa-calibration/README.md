# F542 · A moving cutoff restored the budget and lost useful calls

**Negative on prediction. Budget and missing-source protection passed.**
[Plan](../tasks/00530-recsa-calibration.md) · [Checks](../tasks/00530-recsa-calibration.json)
· [Verified results](/home/user/data/research/llm-fundamentals/exp_00542/001_calibration/verified.json)
· [Runner](../dev/recsa_calibration.py) · [CPU audit](../dev/audit542.py)
· Source `7a383374` · `exp/00542`

On the **same 3,072 new stories**, changing the search method alone
moved the frozen permission rate from **54.05% to 96.92%**. The first
method searches a balanced tree by similarity. The second, RareKeys,
looks for rare word fragments and adjacent pairs, then uses similarity
to choose a second candidate. RareKeys returned candidates that scored
higher on the very evidence the admission rule checks.

Setting the cutoff from earlier scores brought RareKeys back to
**52.64%** of the possible reader calls. The number of missing trials
that got worse fell from 2,171 to 1,064. But the system kept **67.64%**
of the average predictive gain, below the 80% target. The gate still
ranked calls better than random. A simple alternative, taking the
higher of the two key similarities, kept **79.00%** with fewer calls
and only 854 harmed trials. That diagnostic also missed the 85%
target for savings on present trials.

## Primary decision

Compare Past After with Always on RareKeys. The 95% intervals use
whole streams. Differences in savings are in bits per predicted
subword. Positive savings mean more accurate forecasts.

| Check | Requirement | Result |
|---|---|---|
| Call share overall and on questions 97–128 | 45–55% each | 52.64% and 47.14% |
| Savings with the source present | ≥85% retained with lower bound above 75% | 67.27%, margin over 75% of −.002695 [−.004030, −.001232] |
| Balanced savings | ≥80% retained with lower bound above 70% | 67.64%, margin over 70% of −.000449 [−.001178, .000376] |
| Advantage over matched random calls | Positive including lower bound | .002539 [.001773, .003406] |
| Fewer harmed missing trials | ≥50% relative reduction, positive lower bound on change | 50.99% reduction, 36.04 percentage points [34.67, 37.34] |
| Missing cost over Recent | Below .005 including upper bound | −.002313 [−.002883, −.001743] |

The separate test of search method passed. Fixed After admitted
**42.87 percentage points** more on RareKeys than Even [41.02, 44.71].
The required difference was 20 points with a positive lower bound.
The same earlier calibration stories yielded After medians of .0561
for Even and 1.5254 for RareKeys. The original fitting median was
−.0215. These are linear scores, with no probability interpretation.

## Which calls were lost?

On RareKeys, the reader using every opportunity selected the true
passage 1,005 times. Past After kept only 675 of those, versus 731 for
Past Address at exactly the same number of calls. Past Cosine kept
844 while making 208 fewer calls than Past After. Past After's
balanced difference against Past Address was −.001080 [−.001733,
−.000421], and against Past Cosine it was −.002163 [−.002982,
−.001255].

The historical median removed startup expense. It retained only 62.91%
of Always savings with After. The rolling rule saved .000900 more
[.000279, .001525] at a higher call rate. Both variants missed many
useful questions. One explanation worth testing is that overlap is
less informative when the search already selects for overlap.
This experiment identifies a shift in the scores and a change in the
useful ranking. It does not isolate any single input feature.

## What the gate sees

Keep a 128-subword passage from a story. Leave a 96-subword gap.
A new prompt contains the next 96 subwords. The language model
predicts the following 32, seeing each true answer after it issues
its prediction. Two banks each contain 49,152 historical passages.
The first bank contains the correct passage for half the prompts,
the second for the other half. The banks share distractors. They
differ by a group of passages. A missing trial can still find
something useful.

Every search returns two passages before the gate has to decide.

* Even follows a balanced tree of folded keys, keeping a beam of
  64 and ranking the final 192 records by their key scores.
* RareKeys uses up to 16 rare subword or adjacent pair clues, checking
  at most 16 postings per clue. It takes the top lexical result
  and chooses the best key among the next 15.

The [F537](../00537-recsa-selective/README.md) rules are frozen.
After estimates whether paying to read these passages will help.
Address estimates whether either passage is the true source. These
linear scores use the same visible words, rarity, subword and pair
overlap, and key similarities. Cosine uses only the higher key
similarity. They receive neither forecast prices nor answers.
We do supply the moment to consider retrieval.

Fixed uses the median score on F537's fitting data. Anchor takes
the median for the same search method and score across both
[F478](../00478-subword-lexbank/README.md) banks, using no labels.
Past begins with Fixed for eight questions. From question nine
it uses the median of the previous 64 scores, or all earlier scores
if fewer. It updates after every decision, even a refusal.
A tie always declines. Each bank, method and score keeps a
separate history. No information crosses from the paired trial.

On refusal the reader uses Recent alone. Otherwise it runs the
exact [F531 Two](../00531-recsa-stream/README.md) policy. It prices
the visible prompt using each passage, picks one, then mixes that
forecast with Recent. Each true answer updates those mixture weights
only for the remaining answers in that question. Every policy uses
the same frozen reader and the same possible forecasts.

## Measurement

The fresh arrivals come from data33 and data34, sorted by document
index inside each TinyStories shard. Consecutive groups of 128
questions begin with empty score histories. These streams share
the same static historical banks. Their ordering simulates arrival
and their resets expose startup costs. There is no chronological
claim about publication times in the corpus.

A positive saving is fewer bits per predicted subword against
Recent. Balanced averages present and missing savings equally.
The matched random control uses each policy's exact number of
permissions within stream, bank and availability condition. Its
expected benefit is that cell's Always saving times the call
fraction. The scorer alone sees availability. Intervals are 95%
percentile ranges over 5,000 paired draws of whole streams within
each shard, seed 5421. They preserve ordered histories, both banks
and both methods and condition on these banks and reader weights.

Positions count inputs to the language model. Each prompt costs
127 for Recent and an accepted prompt adds 730 for pricing and
255 for the old view. The offline replay computes both choices
on every prompt to compare gates. These counts model what each
policy would spend, excluding search, encoding, batch padding
and transfers. No new wall times were measured.

## Forecasts

Recent cost 2.413565 bits per subword. Each gate row covers
6,144 trials. Retained is the fraction of the corresponding
Always balanced saving. Source used counts correct passages
among the 3,072 present trials. Harmed counts missing trials
that got worse than Recent. Loss sums only those increases,
in whole-continuation bits. Worst is the largest single such loss.

The second table gives matched random contrasts. The third gives
the cost of Past After. Cold covers questions 1–8, early 1–32
and late 97–128 of each stream. Positions are per trial. Past
calls show percentages and 95% intervals. Harmed counts refer
only to that period.

### Even

| Gate | Calls | Present | Missing | Balanced | Retained | Source used | Harmed | Loss | Worst |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Recent | 0.00% | 0.000000 | 0.000000 | 0.000000 | 0.00% | 0 | 0 | 0.00 | 0.00 |
| Always | 100.00% | 0.027903 | 0.003282 | 0.015593 | 100.00% | 839 | 2,164 | 823.09 | 1.97 |
| Fixed After | 54.05% | 0.024262 | 0.001870 | 0.013066 | 83.80% | 777 | 1,028 | 446.58 | 1.97 |
| Anchor After | 49.79% | 0.023838 | 0.001562 | 0.012700 | 81.45% | 761 | 923 | 404.80 | 1.97 |
| Past After | 50.47% | 0.023330 | 0.001567 | 0.012449 | 79.84% | 750 | 947 | 414.29 | 1.91 |
| Fixed Address | 54.65% | 0.024758 | 0.001905 | 0.013332 | 85.50% | 791 | 1,042 | 458.66 | 1.97 |
| Anchor Address | 48.68% | 0.024143 | 0.001635 | 0.012889 | 82.66% | 779 | 893 | 399.70 | 1.97 |
| Past Address | 50.67% | 0.024091 | 0.001762 | 0.012927 | 82.90% | 781 | 942 | 419.19 | 1.91 |
| Fixed Cosine | 54.17% | 0.022367 | 0.002526 | 0.012446 | 79.82% | 706 | 1,038 | 454.71 | 1.97 |
| Anchor Cosine | 49.06% | 0.021580 | 0.002264 | 0.011922 | 76.46% | 679 | 914 | 406.62 | 1.97 |
| Past Cosine | 50.47% | 0.021568 | 0.002351 | 0.011960 | 76.70% | 677 | 954 | 425.67 | 1.97 |

| Score | Calls | Present retained | Balanced saved vs random [95% interval] | Missing calls | Harm reduction |
|---|---:|---:|---:|---:|---:|
| Fixed After | 3,321 | 86.95% | 0.003982 [0.003153, 0.004832] | 1,497 | 52.50% |
| Anchor After | 3,059 | 85.43% | 0.004247 [0.003354, 0.005147] | 1,356 | 57.35% |
| Past After | 3,101 | 83.61% | 0.003926 [0.003084, 0.004797] | 1,383 | 56.24% |
| Past Address | 3,113 | 86.34% | 0.004278 [0.003466, 0.005072] | 1,371 | 56.47% |
| Past Cosine | 3,101 | 77.30% | 0.003606 [0.002842, 0.004385] | 1,417 | 55.91% |

| Period | Fixed calls | Anchor calls | Past calls % [95% interval] | Past positions | Past saved | Always saved | Harmed | Always harmed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cold | 55.21% | 50.78% | 55.21 [48.70, 62.24] | 670.8 | 0.015350 | 0.017782 | 71 | 140 |
| early | 52.93% | 48.18% | 49.67 [47.85, 51.43] | 616.3 | 0.012880 | 0.015383 | 243 | 564 |
| late | 55.14% | 51.17% | 51.04 [48.70, 53.65] | 629.8 | 0.012241 | 0.015683 | 232 | 527 |
| overall | 54.05% | 49.79% | 50.47 [49.74, 51.25] | 624.1 | 0.012449 | 0.015593 | 947 | 2,164 |

### RareKeys

| Gate | Calls | Present | Missing | Balanced | Retained | Source used | Harmed | Loss | Worst |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Recent | 0.00% | 0.000000 | 0.000000 | 0.000000 | 0.00% | 0 | 0 | 0.00 | 0.00 |
| Always | 100.00% | 0.034838 | 0.003226 | 0.019032 | 100.00% | 1,005 | 2,171 | 730.69 | 1.87 |
| Fixed After | 96.92% | 0.034514 | 0.003237 | 0.018876 | 99.18% | 992 | 2,096 | 708.26 | 1.87 |
| Anchor After | 49.93% | 0.021927 | 0.002020 | 0.011973 | 62.91% | 663 | 988 | 332.89 | 1.78 |
| Past After | 52.64% | 0.023434 | 0.002313 | 0.012873 | 67.64% | 675 | 1,064 | 359.46 | 1.78 |
| Fixed Address | 97.88% | 0.034738 | 0.003202 | 0.018970 | 99.67% | 1,001 | 2,111 | 714.17 | 1.87 |
| Anchor Address | 49.95% | 0.024467 | 0.002226 | 0.013347 | 70.13% | 712 | 950 | 333.36 | 1.78 |
| Past Address | 52.64% | 0.025543 | 0.002364 | 0.013953 | 73.32% | 731 | 1,031 | 357.25 | 1.78 |
| Fixed Cosine | 30.49% | 0.022689 | 0.001832 | 0.012260 | 64.42% | 673 | 447 | 189.50 | 1.68 |
| Anchor Cosine | 49.71% | 0.028211 | 0.002435 | 0.015323 | 80.51% | 843 | 853 | 341.35 | 1.87 |
| Past Cosine | 49.25% | 0.027869 | 0.002203 | 0.015036 | 79.00% | 844 | 854 | 340.35 | 1.87 |

| Score | Calls | Present retained | Balanced saved vs random [95% interval] | Missing calls | Harm reduction |
|---|---:|---:|---:|---:|---:|
| Fixed After | 5,955 | 99.07% | 0.000384 [0.000215, 0.000542] | 2,970 | 3.45% |
| Anchor After | 3,068 | 62.94% | 0.002115 [0.001261, 0.003008] | 1,459 | 54.49% |
| Past After | 3,234 | 67.27% | 0.002539 [0.001773, 0.003406] | 1,556 | 50.99% |
| Past Address | 3,234 | 73.32% | 0.003376 [0.002527, 0.004203] | 1,510 | 52.51% |
| Past Cosine | 3,026 | 80.00% | 0.004605 [0.003765, 0.005475] | 1,304 | 60.66% |

| Period | Fixed calls | Anchor calls | Past calls % [95% interval] | Past positions | Past saved | Always saved | Harmed | Always harmed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cold | 96.61% | 48.96% | 96.61 [94.01, 98.70] | 1078.7 | 0.025130 | 0.024770 | 122 | 130 |
| early | 97.14% | 49.02% | 60.48 [58.07, 62.89] | 722.7 | 0.015031 | 0.019937 | 308 | 536 |
| late | 96.35% | 47.85% | 47.14 [45.18, 49.15] | 591.3 | 0.012327 | 0.019908 | 231 | 535 |
| overall | 96.92% | 49.93% | 52.64 [51.51, 53.81] | 645.5 | 0.012873 | 0.019032 | 1,064 | 2,171 |

On RareKeys the rolling gate spent 1,078.7 positions per trial
in the first eight questions and 591.3 in the last 32. Always
costs 1,112 in both periods. The lower late cost accompanied lower
savings. The mean on missing stories improved even though **1,064
of 1,556** admitted missing trials became worse. A minority of
large successes can offset many small losses.

## Verification

Use the [Makefile](Makefile) from this directory with a clean
`OUT`, the original TinyStories shards under the development data
directory, and the pinned archives under `DATA`. Run
`make test preflight`, check [admission](../tasks/00530-recsa-calibration.json),
then run `make run verify`. Both frozen passes used an RTX 4090.

The F478 sampling procedure on the new shards found 2,989 and 3,012 candidate
question windows. Exact training matches excluded five long and
two short candidate windows. The final set uses 3,072 stories,
47,616 distractors and 256 separate pilots. Canonical story hashes
were disjoint from all 154,112 prior F370, F376, F386 and F478
documents. This open experiment left the closed exam sealed.

On the pilots, the true passage saved .103163 bits per subword
against Recent. The minimum required was .02 and a shifted passage
lost .120481. The historical replay reproduced the F537 After, Address and Cosine
permissions and both search methods on 32 rows per bank. Tests
covered future score changes, the first eight queries, ties,
window expiry, stream resets, updates on refusals, matched random
groups and decision boundaries.

A fresh process reproduced the frozen searches, past-only decisions,
forecast costs and statistics exactly. The CPU audit independently
checked the source windows, the training exclusions and the order
within each shard. It reconstructed the postings, rescored the
tree's visited candidates and recomputed the scores, thresholds,
mixture forecasts, random controls, position counts, bootstrap
intervals and decisions. It used the stored keys, tree visits and
per-view language model costs from the repeated GPU run.

## Next test

A way to avoid dropping useful calls is to make each one cheaper.
Try using the hidden states from a passage forecast to score how
well that passage predicts the **already visible** prompt. This
could avoid separate pricing passes. Check the effect of using
the full passage for scoring instead of its last 64 subwords.
Measure the extra vocabulary projections and actual time. Include
the cheap cosine rule and report missing-source harms separately.
