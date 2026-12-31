# F537 · When is an earlier passage worth the work?

**Prediction, protection and time passed on the growing bank.
The gate admitted nearly every trial on transfer.**
[Plan](../tasks/00525-recsa-selective.md) · [Checks](../tasks/00525-recsa-selective.json)
· [Verified results](/home/user/data/research/llm-fundamentals/exp_00537/001_selective/verified.json)
· [Timings](/home/user/data/research/llm-fundamentals/exp_00537/001_selective/timings.json)
· [Data](../dev/recsa_selective_data.py) · [Gates](../dev/recsa_selective_gate.py)
· [Statistics](../dev/recsa_selective_stats.py) · [Benchmark](../dev/recsa_selective_time.py)
· [Runner](../dev/recsa_selective.py) · [Tests](../dev/test_recsa_selective.py)
· [CPU audit](../dev/audit537.py) · Source `8ae9f9c4` · `exp/00537`

**Search first. Check cheap evidence before running the language
model on retrieved passages.** On [F531](../00531-recsa-stream/README.md)'s
growing memory, the learned After rule paid for only 48.8% of the
candidate comparisons. It retained **90.01% of the average gain**
from always checking, cut total time by **26.58%** and reduced the
number of harmed missing-source forecasts from **1,451 to 561**.

The prompt alone gave little guidance. Before searched on 53% of
the trials and kept 51.77% of the gain. A random assignment of the
same number of calls gave a similar result. Once two candidates
were available, simply predicting whether one of them was the source
worked about as well as learning the likely prediction improvement.

**A different search method broke the budget.** On RareKeys the
same After rule admitted 96.8% of trials. It kept 97.52% of the
benefit and reduced missing harms by only 3.56%. That result also
changes the stories and bank size. The test cannot attribute the
failure to search alone.

## Decisions

Only the median After threshold on F531 sets these decisions.
Savings measure the reduction in bits per predicted subword versus
recent text alone. Intervals use paired stories.

| Test | Required | Observed |
|---|---|---|
| Present savings retained | ≥85%, lower bound above 75% | 89.95%, margin over 75% of .005623 [.003948, .007248] |
| Balanced savings retained | ≥80%, lower bound above 70% | 90.01%, margin over 70% of .003881 [.002916, .004884] |
| Gain over random calls | Positive including lower bound | .006377 [.005271, .007493] |
| Reduction in harmed missing trials | ≥50%, positive lower bound on change | 61.34% reduction, 46.35 percentage points [44.17, 48.54] |
| Missing extra cost over Recent | Under .005 including upper bound | −.001084 [−.002243, .000001] |
| Total time ratio vs Always | ≤.80 | .7342 |

A refusal prevents any added loss on that question. Of the 776
missing trials still admitted, **561 got worse**. The worst loss
remained 1.97 bits on a continuation. Harm frequency, severity and
average savings describe different risks.

## What can the reader know when it decides?

Save a 128-subword passage. After 96 hidden subwords the reader gets
a 96-subword prompt, then predicts the next 32. It sees the preceding
true words after each prediction. Every trial gets a Recent forecast
based only on the prompt. A declined trial uses it unchanged.
The experiment supplies the time to consider a lookup.

| Rule | Before search | After retrieval, before pricing |
|---|---|---|
| Recent | Decline | — |
| Always | Search | Read on every trial |
| Before | Require a high predicted value from prompt alone | Read if searched |
| After | Search | Require a high predicted value from prompt and candidates |
| Cascade | Skip the lowest 15% by Before on training | Apply a cutoff on After for half of all training trials |
| Address | Search | Predict whether the two candidates contain the source |
| Cosine | Search | Use larger query-to-key cosine |
| Fast | Search | Same permissions as After, approximate prices |
| AllFast | Search | Read every time, approximate prices |

**Before** uses 25 numbers summarizing the prompt, including
subword diversity, rarity, repetition and where these occur.
Rarity and letter flags come from frozen [F370](../00370-subword-offset/README.md)
tables. There are no names or other hand-selected vocabulary lists
in the rules. **After** adds 34 numbers, the larger value and absolute
gap between two candidates for 17 features. These include key cosine,
matching rare words and matching adjacent subword pairs. Reversing
the two candidates leaves the gate unchanged. No initial decision
uses a forecast price, support condition, record address or target.

If admitted, compare both passages by how well their last 64
subwords help [F258](../00258-subword-dense/README.md) predict
the visible words. Use [F524](../00524-recsa-utility/README.md)'s
frozen learned mixture and combine all old weight on its preferred
passage. Forecast from that passage in full alongside Recent.
After each answer, multiply each view's weight by the probability it
assigned the answer and normalize. Reset at the next question.
Exact pricing costs 730 input positions. The approximate path takes
413 positions and can change prices through BF16 rounding.

## Fitting without test evidence

Only [F455](../00455-subword-runfair/README.md)'s 1,396 paired
Catch stories provided fitting rows. They come from F376 and were
also used in the earlier reader development. Fit each value rule
to the bits saved by Always on a whole continuation against Recent.
Weight a positive example by the amount saved. Charge any loss to
the negative class and add .25 bits of negative weight for every
call. Address uses a binary source hit with the same features as
After. Fit linear logistic scores with standardized columns, a
.01 penalty on squared slopes divided by two, unpenalized intercept
and a damped Newton solver. Set the primary thresholds to the
median score on training data. Cascade also calibrates its second
threshold on training questions that pass the first check.
Every threshold and weight was frozen before evaluation.

* [F531](../00531-recsa-stream/README.md) uses the first eligible
  snapshot in [F460](../00460-subword-pageclose/README.md)'s growing
  Cap index. Paired bank sizes increase from 19,968 to 24,576 records.
  First eligibility uses the labeled source for scheduling alone.
  On 1,587 stories the source was already available at the first
  snapshot. The remaining groups have 105, 116 and 112 stories.
* [F478](../00478-subword-lexbank/README.md) uses RareKeys. The first
  result comes from literal overlap. A learned key selects from
  the next 15. Each bank holds 49,152 records. Transfer therefore
  changes both the population and the candidate distribution.

Check distinct canonical documents across the F370 training set
and F376, F386 and F478 source populations. These are reused open
questions. Both banks see the same prompt. They differ by a group of
stories. A missing trial can contain another relevant passage.
The closed exam stayed sealed.

## Statistical and timing controls

For the control, distribute exactly the same call count randomly
within each source bank, availability condition and first eligible
snapshot or transfer shard. The expected saving is the proportion
called times the saving from using the corresponding reader on
every trial in that group. This uses labels only for evaluation.
Recompute these products within 5,000 stratified bootstrap draws
of paired stories, seed 5371. Report 95% percentile intervals.

Use the same 512 F531 query rows from each **full** bank for timing.
Warm all nine paths, then rotate the order through nine synchronized
rounds on an isolated RTX 4090. Compact the queries passing each
stage and charge all transfers and padding. F258 uses 32-row batches.
A trial costs 127 positions if declined. Each admitted trial adds
730 or 413 for pricing and 255 for the older prediction. Search,
feature calculation and the F370 encoder add time outside these
F258 position counts. Exclude loading and bank construction.
These times measure batch throughput. They do not establish
per-token latency or the cost of F478's different search.

## Forecasts on the growing bank

Each of 1,920 questions runs once with and once without its source.
Search and Price are percentages across both trials. Savings are in
bits per predicted subword versus Recent at 2.555944 bits.
Balanced averages both conditions equally. Harm counts missing trials
whose whole continuation cost more than Recent. Of 671 correct
sources among the two candidates, Chosen counts how many were read.

| Policy | Search | Price | Present | Missing | Balanced | Harm | Chosen |
|---|---:|---:|---:|---:|---:|---:|---:|
| Recent | 0.0% | 0.0% | .000000 | .000000 | .000000 | 0 | 0 |
| Always | 100.0% | 100.0% | .037606 | .001181 | .019393 | 1,451 | 650 |
| Before | 53.0% | 53.0% | .019656 | .000425 | .010040 | 779 | 329 |
| After | 100.0% | 48.8% | .033827 | .001084 | .017456 | 561 | 589 |
| Cascade | 86.6% | 49.0% | .031510 | .000727 | .016119 | 596 | 535 |
| Address | 100.0% | 47.2% | .033980 | .001067 | .017523 | 527 | 605 |
| Cosine | 100.0% | 44.2% | .029036 | .000543 | .014789 | 539 | 500 |
| Fast | 100.0% | 48.8% | .033800 | .001115 | .017458 | 561 | 589 |
| AllFast | 100.0% | 100.0% | .037548 | .001166 | .019357 | 1,453 | 650 |

### Did selection help at the same number of calls?

| Policy | Matched random savings | Improvement over matched random [95% interval] |
|---|---:|---:|
| Before | .010253 | −.000213 [−.001496, .001069] |
| After | .011079 | .006377 [.005271, .007493] |
| Cascade | .010787 | .005331 [.004170, .006464] |
| Address | .010880 | .006644 [.005543, .007772] |
| Cosine | .009730 | .005060 [.003761, .006258] |
| Fast | .011059 | .006399 [.005291, .007512] |

### What happened on missing-source questions?

Loss counts only additional cost above Recent. Average that cost
over all missing questions, including declined and improved calls
as zero. Worst is the largest cost for a whole continuation.

| Method | Calls | Harm | Above 1 bit | Loss | Worst | First subword savings |
|---|---:|---:|---:|---:|---:|---:|
| Always | 1,920 | 1,451 | 62 | 0.2630 | 1.9672 | −.001473 |
| Before | 1,017 | 779 | 35 | 0.1439 | 1.8354 | .000783 |
| After | 776 | 561 | 37 | 0.1202 | 1.9672 | .000401 |
| Cascade | 811 | 596 | 37 | 0.1230 | 1.9441 | .001173 |
| Address | 728 | 527 | 38 | 0.1143 | 1.9672 | −.003152 |
| Cosine | 733 | 539 | 38 | 0.1146 | 1.9672 | .000425 |
| Fast | 776 | 561 | 37 | 0.1203 | 1.9665 | .000435 |
| AllFast | 1,920 | 1,453 | 60 | 0.2634 | 1.9665 | −.001538 |

### Other training cutoffs

The number in the first column gives the policy’s target percentage
of accepted training rows. Evaluation call rates can differ.

| Policy | Search | Price | Present | Balanced | Missing harm |
|---|---:|---:|---:|---:|---:|
| Before 25 | 28.2% | 28.2% | .010890 | .005417 | 418 |
| Before 75 | 77.0% | 77.0% | .029646 | .015354 | 1,121 |
| After 25 | 100.0% | 23.9% | .027028 | .013849 | 190 |
| After 75 | 100.0% | 73.2% | .036757 | .018984 | 971 |
| Cascade 25 | 86.6% | 24.2% | .025779 | .013134 | 218 |
| Cascade 75 | 86.6% | 74.9% | .033073 | .017126 | 1,048 |
| Address 25 | 100.0% | 22.1% | .028712 | .014485 | 154 |
| Address 75 | 100.0% | 71.3% | .037183 | .019314 | 935 |
| Cosine 25 | 100.0% | 19.1% | .016752 | .008579 | 186 |
| Cosine 75 | 100.0% | 70.8% | .035452 | .018560 | 938 |

## Transfer to RareKeys

Each of 3,072 questions runs once with and once without its source.
Search and Price are percentages across both trials. Savings are in
bits per predicted subword versus Recent at 2.411333 bits.
Balanced averages both conditions equally. Harm counts missing trials
whose whole continuation cost more than Recent. Of 1,052 correct
sources among the two candidates, Chosen counts how many were read.

| Policy | Search | Price | Present | Missing | Balanced | Harm | Chosen |
|---|---:|---:|---:|---:|---:|---:|---:|
| Recent | 0.0% | 0.0% | .000000 | .000000 | .000000 | 0 | 0 |
| Always | 100.0% | 100.0% | .035207 | .004621 | .019914 | 2,192 | 1,024 |
| Before | 51.8% | 51.8% | .017833 | .002932 | .010382 | 1,116 | 519 |
| After | 100.0% | 96.8% | .034489 | .004351 | .019420 | 2,114 | 1005 |
| Cascade | 85.0% | 83.4% | .030374 | .004344 | .017359 | 1,814 | 855 |
| Address | 100.0% | 97.9% | .034596 | .004453 | .019525 | 2,137 | 1019 |
| Cosine | 100.0% | 30.4% | .021236 | .000975 | .011106 | 496 | 670 |
| Fast | 100.0% | 96.8% | .034493 | .004330 | .019411 | 2,116 | 1004 |
| AllFast | 100.0% | 100.0% | .035210 | .004611 | .019910 | 2,194 | 1023 |

### Did selection help at the same number of calls?

| Policy | Matched random savings | Improvement over matched random [95% interval] |
|---|---:|---:|
| Before | .010296 | .000087 [−.000897, .001076] |
| After | .019349 | .000071 [−.000218, .000319] |
| Cascade | .016632 | .000727 [.000065, .001362] |
| Address | .019562 | −.000037 [−.000340, .000208] |
| Cosine | .007153 | .003953 [.002997, .004894] |
| Fast | .019345 | .000066 [−.000223, .000315] |

## Measured time at 24,576 records per bank

Milliseconds per 1,024 trials. Median and range across nine rounds.
Ratio is the median of paired elapsed times divided by Always.
Positions per trial count F258 inputs before and after padding.
Queries reports the number actually searched. Encoded includes
the F370 query encoder’s copies to fill 512-row batches.

| Policy | Queries | Encoded | Priced | Positions | Time [min, max] | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| Recent | 0 | 0 | 0 | 127.0 / 127.0 | 104.4 [101.6, 105.7] | 0.085 |
| Always | 1,024 | 1,024 | 1,024 | 1112.0 / 1112.0 | 1226.0 [1193.8, 1232.8] | 1.000 |
| Before | 547 | 1,024 | 547 | 653.2 / 681.1 | 739.3 [723.2, 749.7] | 0.604 |
| After | 1,024 | 1,024 | 514 | 621.4 / 641.3 | 898.4 [885.4, 905.2] | 0.734 |
| Cascade | 884 | 1,024 | 532 | 638.7 / 650.3 | 856.4 [842.5, 873.8] | 0.698 |
| Address | 1,024 | 1,024 | 509 | 616.6 / 641.3 | 899.1 [886.7, 910.9] | 0.735 |
| Cosine | 1,024 | 1,024 | 468 | 577.2 / 588.7 | 821.6 [811.0, 835.1] | 0.673 |
| Fast | 1,024 | 1,024 | 514 | 462.3 / 476.9 | 750.5 [740.7, 840.2] | 0.616 |
| AllFast | 1,024 | 1,024 | 1,024 | 795.0 / 795.0 | 934.6 [920.0, 941.7] | 0.762 |

## Faster prices with learned weights

On F531, Fast used After's exact same calls but ran the approximate
pricing path tested with a fixed rule in F531. It retained 90.02%
of Always's balanced gain for **38.37% less time** than Always.
After minus Fast was −.000002 [−.000051, .000035] bits. Neither
reader eliminates the cost of searching. Fast still took roughly
seven times as long as Recent for these batches.

With calls forced on every trial, approximate pricing changed the
preferred passage 15 times in 3,840 trials. Four changes remained
among After's admitted trials. The mean absolute change in the
initial weight on Recent was .00234, with maximum .03138. AllFast's
difference versus Always was −.000036 [−.000122, .000040] bits.
On transfer, 33 of 6,144 selections changed, including 31 of the
admitted trials. After minus Fast was .000008 [−.000044, .000064].
These are diagnostic estimates. Similar averages can hide different
decisions on individual stories.

## Verification and next test

Use the [Makefile](Makefile) with a free 4090, an empty `OUT` and
the pinned F258, F370, F376, F386, F443, F447, F455, F460, F478,
F524, F527 and F531 archives under `DATA`. Run `make test preflight`,
check [the qualification criteria](../tasks/00525-recsa-selective.json)
and run `make run verify`.

The input checks covered 154,112 documents. Supplying the true record
saved .105732, .122019 and .109490 bits on the fitting, primary and
transfer panels, all above .02. On 64 fitting trials the reader
helped 22 and also made mistakes. Replay recovered all 64 checked
forecasts per panel. In the forced sparse check, 128 prompts resulted
in 64 searches and 32 priced decisions. The 96 bypassed predictions
matched Recent exactly. Tests covered reversed candidates, the
separate information available at each stage, padding and matched
random counts. Timed permissions and forecasts recovered the archived
replay. A fresh process reproduced the fit, routing and forecasts.
The CPU audit shares the archive loader and F524's numerical reader
replay. It independently checks the features, optimality conditions,
thresholds, predictions, uncertainty intervals and timing arithmetic.

The next test should separate the change in gate scores from a change
in how well they rank useful calls. On the **same questions**, compare
the two retrieval methods. Recalibrate a call budget using only prior
unlabeled prompts from the same search system and compare with the
fixed cutoff. Keep the uncalibrated result, matched random control and
source classifier. The original transfer test shows why averaging
predictive gains alone would miss a nearly disabled gate.
