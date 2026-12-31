# F531 · Faster evidence for a growing bank

**Forecast, practical transfer and exact pricing passed after a
blocked first attempt. The original single-pass claim failed.**
[Plan](../tasks/00519-recsa-stream.md) · [Checks](../tasks/00519-recsa-stream.json)
· [Verified results](/home/user/data/research/llm-fundamentals/exp_00531/001_stream/verified.json)
· [Timing log](/home/user/data/research/llm-fundamentals/exp_00531/001_stream/timings.json)
· [Data](../dev/recsa_stream_io.py) · [Reader](../dev/recsa_stream_read.py)
· [Statistics](../dev/recsa_stream_stats.py) · [Benchmark](../dev/recsa_stream_bench.py)
· [Tests](../dev/test_recsa_stream.py) · [Audit](../dev/audit531.py)
· Plan `2354d8b6` · Amendment `77884316` · Source `222925d3` · `exp/00531`

**Learning how much to trust the older passage improved prediction
for 1.41% more time than the previous rule.** On a growing bank
the learned reader saved .019393 bits per predicted subword against
recent text alone, up from .017151 with the same reading budget.
The gain came from cases with the source present. When it was
missing, average savings fell from .001775 to .001181. The learned
reader made 1,451 of 1,920 such stories more expensive.

**Sharing only computations that reproduced the original scores
cut total time by 14.12%.** The more aggressive shortcut saved
another 24.23% on the previous weighting rule, but it changed 29
of 3,840 decisions. It needs separate validation with learned weights.

Even after the exact speedup, the learned two-view reader took
11.7 times as long as recent text alone. Scoring how well retrieved
passages explain the visible words and finding them in the first
place accounted for most of that time.

**Soft** combines recent text with a selected passage using a
fixed decision rule. **Two** uses the same search and price checks
but learns how much weight to give each retrieved passage. **Three**
reads both retrieved passages alongside recent text. The model and
all weighting rules stayed frozen during this evaluation.

## Decisions

* **Forecast.** Two beat Soft by .002242 balanced bits per subword,
  above the .001 target with a positive lower 95% bound of .001402.
  The upper bound on extra cost against Recent with the source
  missing was .000254, below .005.
* **Practical transfer.** The median paired time ratio for Two
  versus Soft was 1.0141, below 1.10.
* **Exact pricing.** The median paired ratio for Soft versus
  Legacy was .8588, below .90. All exact prices matched.
  The more aggressive Single version was excluded from this decision.

## Forecast scores

Positive savings mean better predictions than Recent. Balanced
savings average source-present and source-missing trials equally.
Each column of pairs shows present / missing. First subword measures
the prediction before any answer has affected the weights. Harm
counts the stories where the whole continuation cost more.

| Policy | Balanced | Savings | First subword | Harm | Preferred |
|---|---:|---:|---:|---:|---:|
| Recent | .000000 | .000000 / .000000 | .000000 / .000000 | 0 / 0 | — |
| First | −.078520 | −.049854 / −.107186 | −.099673 / −.176379 | 1,201 / 1,491 | 543 |
| Soft | .017151 | .032526 / .001775 | .032732 / .002999 | 1,123 / 1,468 | 630 |
| Two | .019393 | .037606 / .001181 | .035323 / −.001473 | 1,109 / 1,451 | 650 |
| Three | .020716 | .038496 / .002936 | .039950 / .001143 | 1,065 / 1,388 | 650 |
| Linear | .020341 | .037785 / .002897 | .037521 / −.000551 | 1,079 / 1,396 | 653 |
| Single | .017158 | .032457 / .001859 | .032747 / .004647 | 1,124 / 1,469 | 629 |

Preferred counts how often the correct record received the larger
of the two older weights when available. For First it counts top
search hits. The source reached the last two on 671 of 1,920
questions. Recent cost 2.555944 bits per predicted subword.
Legacy and Soft gave identical forecasts.

| Paired difference | First eligible snapshot | Full bank |
|---|---:|---:|
| Two over Soft | .002242 [.001402, .003078] | .002209 [.001303, .003112] |
| Two extra cost over Recent when missing | −.001181 [−.002656, .000254] | −.001139 [−.002625, .000285] |
| Three over Two | .001323 [.000811, .001879] | .001329 [.000888, .001798] |
| Linear over Three | −.000374 [−.000607, −.000144] | −.000469 [−.000719, −.000232] |
| Single over Soft | .000007 [−.000132, .000141] | .000097 [−.000037, .000238] |

Use 5,000 stratified bootstrap draws of stories, keeping both
conditions and all policies together within each source bank and
first eligible snapshot. Intervals are the 2.5th and 97.5th
percentiles, seed 5312. Only the first eligible snapshot counts
toward the forecast decision. Full uses the same stories again.

### Balanced savings by first eligible snapshot

The first four columns use different groups of stories. The next
column includes only the 623 stories with entirely new observations
relative to F386. The last one repeats all stories at full size.

| Policy | 52 | 56 | 60 | 64 | New observations | Full |
|---|---:|---:|---:|---:|---:|---:|
| First | −.076048 | −.097413 | −.108746 | −.064522 | −.092450 | −.078213 |
| Soft | .017996 | .016639 | .006672 | .016510 | .013625 | .016783 |
| Two | .020364 | .015110 | .007754 | .021704 | .014363 | .018993 |
| Three | .021685 | .016905 | .008801 | .022890 | .015773 | .020321 |
| Linear | .021379 | .016357 | .007952 | .022209 | .015191 | .019852 |
| Single | .017972 | .016639 | .006964 | .016660 | .013459 | .016881 |

## Wall clock

Warm each reader once, then time eight cyclically rotated orders
on the same 512 queries per bank selected without replacement at
full size, seed 5311. Times are milliseconds per 1,024 trials,
median and range of full rounds. Positions count F258 inputs per
trial. Phase columns are separate medians and need not add.
Read includes the final language model calls and mixture updates.

| Policy | Positions | Full time [min, max] | Query and search | Pricing | Weights | Read |
|---|---:|---:|---:|---:|---:|---:|
| Recent | 127 | 102.3 [101.7, 102.9] | 0.0 | 0.0 | 0.0 | 102.3 |
| First | 255 | 452.7 [451.7, 455.2] | 348.1 | 0.0 | 0.0 | 104.5 |
| Legacy | 1,302 | 1373.4 [1370.3, 1404.6] | 347.2 | 818.1 | 1.0 | 207.6 |
| Soft | 1,112 | 1181.2 [1177.1, 1193.7] | 347.9 | 624.9 | 1.0 | 207.5 |
| Two | 1,112 | 1198.8 [1194.0, 1210.3] | 348.3 | 623.8 | 17.6 | 209.5 |
| Three | 1,367 | 1301.4 [1299.0, 1327.3] | 348.5 | 627.0 | 17.4 | 309.3 |
| Linear | 1,367 | 1289.8 [1284.7, 1322.7] | 348.7 | 625.2 | 6.3 | 310.3 |
| Single | 795 | 894.7 [893.9, 897.7] | 348.0 | 339.3 | 1.2 | 207.4 |

The RTX 4090 was isolated from other compute jobs during timing.
One CPU thread handled index search and weighting. Synchronize the
GPU before and after each timed call. Include transfers, query
encoding and search whenever used. Each policy computed its own
prices, weights and required forecasts. No cached forecasts or
archive reads entered the timed calls. These are batch throughput
measurements with 32 rows per F258 call. They give no estimate
of interactive generation latency.

Incremental writes, key creation and index construction took
4.349 and 4.101 seconds for the two banks outside those timings.
Each full index allocated 16,889,671 bytes of array payload and
counter storage. These costs exclude model parameters and workspace.

## What was held fixed

Replay [F460](../00460-subword-pageclose/README.md)'s Cap index.
Both banks grow as 128-subword passages arrive. A frozen F370 encoder
gives each half of a passage a key. Add the two unit directions, store
the sum at half precision and build a tree with bounded content
reorganization. At query time search the current tree with one
64-branch beam. It scores 192 individual records and returns two.
Each question exposes 96 subwords, separated from the stored passage
by a hidden gap of 96. Score the next 32 one by one with frozen F258.

Evaluate each story at the first of four snapshots containing its source.
Repeat the same question at the same snapshot in the opposite bank,
where a different group of records replaces the source group. Only
the evaluator uses source addresses or availability. The whole
schedule uses 1,920 paired stories.

| Snapshot in chunks | Records per bank | First eligible stories |
|---:|---:|---:|
| 52 | 19,968 | 1,587 |
| 56 | 21,504 | 105 |
| 60 | 23,040 | 116 |
| 64 | 24,576 | 112 |

This reuses open F386 documents, disjoint from F376 fitting stories.
All 32 target positions follow the entire F386 window. For 623
stories the observed 96 also lie entirely beyond that window.
The experiment reuses F460 endings. Previous experiments have
already scored these continuations. Exact repeats with F257
training material were screened by F460. Short phrases can recur.
The closed exam stayed sealed.

### Choose before observing any targets

* **Recent** predicts from the visible text. **First** reads the top
  retrieved passage and visible text directly.
* **Legacy** uses the original Soft rule and its original pricing.
  Compare the two passages by the cost of the visible text. Start the
  cheaper one at .75 if accepted and .0625 otherwise. Recent gets the
  balance. **Soft** keeps those exact prices and shares matching
  computations. **Single** applies the same rule to approximate prices.
* **Two** uses [F524](../00524-recsa-utility/README.md)'s frozen scorer
  to set trust in older text and pick which passage to read.
  **Three** keeps both. **Linear** reads both using the 43-parameter
  score from [F527](../00527-recsa-assignment/README.md). These three
  use Soft's exact prices and start with at least .25 on Recent.

Pricing uses the final 64 of each older passage. Forecasting with a
passage uses the full 128. Each view sees all preceding true answers.
Combine probabilities first, then update the weights by each view's
likelihood for the actual subword and normalize for the next one.
Reset for each question. Every parameter and threshold stayed frozen.
The reader received a query at a prescribed boundary. It did not have
to decide autonomously when to search.

## Why the one-pass version changed prices

The [original qualification](/home/user/data/research/llm-fundamentals/exp_00531/blocked/preflight_unfused.log)
stopped before admission. A causal pass at length 159 can return the
same mathematical predictions as passes at lengths 95, 127 and 159.
The BF16 implementation differed on all 2,048 middle-block prices
in the first 32 questions. The largest absolute difference was
.161207 bits. The first and last blocks agreed exactly.

A [synthetic comparison](/home/user/data/research/llm-fundamentals/exp_00531/blocked/f531synth.py)
with random weights and inputs located the first 127-versus-159
difference at the first layer's projection of queries, keys and
values, before computing attention. At lengths 63 versus 95, the
first difference appeared at that layer's feedforward output.
Even if two inputs share exactly the same prefix, changing a
matrix shape can change rounding.

The [amendment](../tasks/00519-recsa-stream.md) kept the exact
price requirement and shared the parts that matched. For each
candidate use one 159-position pass for the first and last blocks,
and one 127-position pass for the middle block. Keep both reference
passes. This reduces the visible pricing cost from 920 to 730
positions. The original 413-position proposal from
[F401](../00401-subword-weightupdate/README.md) is measured as
a separate diagnostic. It uses one 159-position pass per candidate
and one 95-position pass for Recent.

### How much drift mattered

On the first eligible snapshot, Single changed all 245,760 middle
candidate prices and all 122,880 first reference prices. The
remaining blocks agreed exactly. Absolute differences averaged
.006014 bits across **all** candidate prices and .008665 across
all reference prices. The largest changes were .329260 and
.269056 bits. Single chose another candidate eight times and
changed whether to give high trust 21 times. Those 29 changes
occurred on separate trials.

The mean effect on log loss was small and uncertain. Across the
full bank Single changed six rankings and 19 high-trust decisions.
Both comparisons reuse the same questions. The experiment supports
a distinction between exact equivalence, which failed, and similar
average predictive utility, which remains plausible.

### Which reader to carry forward

Two gained .005079 bits with the source, compared with Soft, but
lost .000594 on the missing trials and .001529 on the 105 questions
entering at 56 chunks. Its first missing subword was also worse than
Recent. More often choosing the right source is insufficient on its
own. Reading the top hit unconditionally cost an extra .078520
balanced bits compared with Recent.

Three gave the best average score. It used 10.15% more time than
Soft. Replacing its attention scorer with Linear reduced the
weighting step from 17.4 ms to 6.3 ms per 1,024 trials. It saved
little time overall and gave up .000374 balanced bits. The larger
opportunity is to reduce visible pricing. Next, measure Single's
effect on the frozen learned weights and on individual forecasts
against the exact Two and Three versions. Keep the candidate and
missing-source controls. Also compare with skipping retrieval on
easy questions using only evidence available before pricing.

## Reproduction and verification

Use the [Makefile](Makefile) on a 4090 with the pinned F258,
F370, F376, F386, F460, F524 and F527 archives under `DATA`.
Choose an empty `OUT`. Run `make test preflight`, check the
[criteria](../tasks/00519-recsa-stream.json), then `make run verify`.
The timing harness checks for other compute processes on the GPU
at round boundaries. Rerun wall times will vary.

The revised qualification matched 512 searches and all pilot
prices, decisions and forecasts on 32 questions, including three
accepted and 29 declined. Changing late inputs left earlier costs
unaltered. The source and fit checks covered 103,168 documents.
Supplying the correct passage directly saved .122019 bits,
above the .02 minimum. No labels, hidden gap or unobserved answer
entered search, pricing or the initial weights.

The main replay matched the F460 keys, finalists, exact prices and
Soft choices and checked the selected and Recent forecasts against
the archive. Both banks' choices were saved before scoring any new
continuation. Timed predictions matched the scoring run.
A fresh process repeated index construction and scoring. The CPU
audit shares the archive checks and F524's numerical attention
replay. It reconstructs both schedules, scores the mixtures from
cumulative prefix probabilities and checks drift, confidence bounds,
timing arithmetic and decisions. Timing measurements themselves
are from the original run.
