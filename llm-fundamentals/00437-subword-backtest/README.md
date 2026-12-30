# F437 · Reuse four reading rules and their old cutoffs on new stories

**Fixed and Soft confirmed. Strict inconclusive.**
[Plan](../tasks/00425-subword-backtest.md) · [Checks](../tasks/00425-subword-backtest.json)
· [Replay](../dev/subword_backtest.py) · [Panel](../dev/backtest_probe.py)
· [Decision](../dev/backoff_probe.py) · [Tests](../dev/test_subword_backtest.py)
· [CPU audit](../dev/audit437.py)
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00437/001_backtest/verified.json)

**Keeping both predictions worked on different stories without
fitting new thresholds.** Both mixtures retained at least 99%
of the original gain when the source was present. Average missing
cost also passed on both indexes. Updating the weights kept the
worst loss within two bits per question, yet it made more than
eight in ten missing cases slightly worse. A stricter cutoff
hurt only four to eight cases out of 1,536. Its retained benefit
on Mixed was too uncertain to clear the 90% requirement.

## Keep the thresholds, replace the stories

[F436](../00436-subword-backoff/README.md) reused known stories
from [F430](../00430-subword-trust/README.md). Here we take the next
1,536 eligible but previously unscored windows from that same
permutation of open TinyStories. There is one window per story.
Each holds 64 stored subwords followed by 32 observed and 32 future.
Exclude overlap of four consecutive IDs between source and observed.
No string of 16 observed IDs occurs in any earlier source.

Each of two banks holds 768 eligible stories. Add 256 shorter
stories per bank to maintain 1,024 records. All 604 shorter
candidates survived the uniqueness and 16-ID checks. Draw 512
without replacement with seed 4371, then shuffle record pairs
inside each bank. F354 Split wrote every even address and F396
Practice every odd one. Every date in each bank has 384 eligible
stories and 128 distractors. F411 Pair reads all the roots.
Use decoded text to refresh the learned keys. The payload and
models stay frozen.

Use the eight strongest word-overlap matches (**Lexical**)
or six plus two new matches from a learned index (**Mixed**).
Both methods keep the candidate that gives F258 the lowest total
cost predicting the observed 32 subwords. Compare the gap to
the next best cost against **unchanged** cutoffs from the old
calibration banks. Test each query in its own bank and the
other one. The reader receives earlier true answers as it
predicts each of the 32 future subwords.

* **Hard** uses the winner only if the observed lead exceeds
  24.38601 bits for Lexical or 23.18889 bits for Mixed. Otherwise
  use **Recent**, which reads only the observed text.
* **Strict** raises the cutoffs to 34.59883 and 35.67056.
  The two settings limited wrong admissions on the original
  calibration sample to about 5% and 1% respectively.
* **Fixed** gives the winner 75% probability weight on a Hard
  acceptance and 6.25% otherwise. Recent takes the remainder.
* **Soft** starts from Fixed, multiplies both weights by the
  respective probabilities of each answer after it arrives and
  normalizes. Start over on each question.

## How well do they predict?

Recent cost 2.45972 bits per subword. Giving the correct decoded
passage by address cost 2.17746. Giving the next passage in that
bank cost 2.87304. Lexical offered 951 true sources and Mixed offered
931. Both picked the true source whenever it was available among the
eight. The following table shows savings over Recent in bits per
subword, and the percentage of Hard's present gain retained.

| Index | Rule | Present savings | Retained | Missing savings |
|---|---|---:|---:|---:|
| Lexical | Hard | +0.15392 | 100% | −0.00863 |
| Lexical | Strict | +0.14469 | 94.01% | −0.00060 |
| Lexical | Fixed | +0.15421 | 100.19% | +0.00186 |
| Lexical | Soft | +0.15775 | 102.49% | +0.00108 |
| Mixed | Hard | +0.15286 | 100% | −0.00754 |
| Mixed | Strict | +0.13855 | 90.64% | −0.00018 |
| Mixed | Fixed | +0.15148 | 99.10% | +0.00291 |
| Mixed | Soft | +0.15297 | 100.07% | +0.00159 |

### When we paid for an irrelevant passage

All 1,536 questions lack their source in this test. Gross harm
uses bits per subword, setting improvements to zero before
averaging over all questions. The last three columns use each
full 32-subword continuation.

| Index | Rule | Gross harm | Questions hurt | Over 2 bits lost | Worst loss in bits |
|---|---|---:|---:|---:|---:|
| Lexical | Hard | 0.00954 | 54 | 48 | 29.562 |
| Lexical | Strict | 0.00085 | 8 | 6 | 7.849 |
| Lexical | Fixed | 0.00695 | 684 | 31 | 12.272 |
| Lexical | Soft | 0.00406 | 1,286 | 0 | 2.000 |
| Mixed | Hard | 0.00896 | 54 | 46 | 29.562 |
| Mixed | Strict | 0.00022 | 4 | 2 | 4.010 |
| Mixed | Fixed | 0.00672 | 668 | 35 | 12.272 |
| Mixed | Soft | 0.00400 | 1,277 | 0 | 2.000 |

Soft guarantees at least one quarter of Recent's full sequence
probability on any accepted passage. Its bound is even tighter on
a declined passage, 0.09311 extra bits since Recent keeps 15/16.
These guarantees refer to scoring the same sequence as each true
word arrives. They do not cover generating different text.

## Decision on transfer

For each policy require all three conditions on both indexes,
including adverse 95% interval endpoints. Use 5,000 paired story
bootstrap draws within bank and date with seed 4372. The intervals
condition on the two banks and frozen readers and thresholds.

| Index | Rule | Min present gain above 90% of Hard | Max missing cost vs Recent | Min missing gain vs Hard |
|---|---|---:|---:|---:|
| Required | | ≥0 | ≤0.005 | >0 |
| Lexical | Strict | +0.00168 | +0.00145 | +0.00504 |
| Lexical | Fixed | +0.01353 | +0.00005 | +0.00838 |
| Lexical | Soft | +0.01634 | +0.00028 | +0.00687 |
| Mixed | Strict | **−0.00370** | +0.00045 | +0.00429 |
| Mixed | Fixed | +0.01230 | −0.00102 | +0.00849 |
| Mixed | Soft | +0.01371 | −0.00021 | +0.00635 |

The only missed bound was Strict on Mixed. Its margin over
90% of Hard was 0.00098 [−0.00370, 0.00542] bits per subword.

The comparison of the two ways to blend was less conclusive here
than in F436. Savings of Soft over Fixed with the source present
were 0.00353 [0.00173, 0.00545] on Lexical and 0.00149
[−0.00004, 0.00307] on Mixed. With the source missing, Fixed
saved 0.00077 [−0.00077, 0.00223] and 0.00132 [−0.00022, 0.00284]
over Soft respectively. Of those four contrasts only the first
cleared zero.

## What changed by writer?

Entries give present and missing results in that order. Split
and Practice are average savings over Recent by source date.
In missing cases use the date of the excluded source. The last
two columns give the mean probability weight on the candidate.

| Index | Rule | Split | Practice | First weight | Last weight |
|---|---|---|---|---|---|
| Lexical | Hard | .16465 / −.00936 | .14318 / −.00790 | .6243 / .0423 | unchanged |
| Lexical | Strict | .15465 / −.00056 | .13474 / −.00065 | .5788 / .0059 | unchanged |
| Lexical | Fixed | .16455 / .00288 | .14388 / .00083 | .4917 / .0916 | unchanged |
| Lexical | Soft | .16855 / .00084 | .14695 / .00132 | .4917 / .0916 | .5882 / .0673 |
| Mixed | Hard | .16450 / −.00834 | .14122 / −.00674 | .6139 / .0495 | unchanged |
| Mixed | Strict | .15035 / −.00028 | .12675 / −.00008 | .5501 / .0033 | unchanged |
| Mixed | Fixed | .16224 / .00345 | .14071 / .00237 | .4846 / .0965 | unchanged |
| Mixed | Soft | .16386 / .00076 | .14208 / .00242 | .4846 / .0965 | .5775 / .0734 |

Dates here contain different stories. Even the direction of
the difference by date switched from F436. To isolate changes
to the decoder, preserve the same records at each writing date.

## Work, checks and limits

All methods pay 8 times 95 reader positions for selection and
then 127 positions with the candidate or 63 with Recent. Charge
both for mixtures, 950 reader positions per query. Mixed compares
all records twice, once per index. These counts exclude decoding,
encoding, indexing, mixture arithmetic and padding.

| Index | Rule | Accepted present / missing | True accepted | Positions present / missing |
|---|---|---:|---:|---:|
| Lexical | Hard | 959 / 65 | 937 | 863.0 / 825.7 |
| Lexical | Strict | 889 / 9 | 881 | 860.0 / 823.4 |
| Mixed | Hard | 943 / 76 | 922 | 862.3 / 826.2 |
| Mixed | Strict | 845 / 5 | 840 | 858.2 / 823.2 |

The first preflight stopped on a typo in the expected F436 digest.
Checked both archived copies and the matching original scores,
corrected the literal and reran qualification. No thresholds changed.
Four tests and all seven groups passed. Each bank had at least
12,182 future positions absent from its own sources against 12,000
required. Across banks and dates, at least 487 of 512 total roots
and 363 of 384 eligible ones decoded exactly, both above the 85%
floor. Minimum Lexical and Learned coverage was 225 and 80 of 384
against 40% and 10% floors. Displaced hits never exceeded eight
against a 5% ceiling. Supplying the true address saved at least
0.27360 over Recent and 0.68362 over Wrong against 0.10 and 0.20
requirements.

Checked query independence, causal scoring and updates, gate
thresholds and ties, positions, probabilities and verdicts.
Models and roots stayed frozen. A fresh process matched arrays
and scores. A separate CPU audit reconstructed the panel, 6,144
scored lists, trajectories, 38 intervals and decisions. No
training or closed data. Earlier studies may have used this
open stream. This checks transfer across stories in a single
domain with adjacent questions and the same frozen readers.

Use source `2990749d`, F257, F258, F354, F396, F411, F425, F430
and F436 archives with the [Makefile](Makefile) on GPU 1, a 4090.

```sh
export OUT=$(mktemp -d)
make test preflight
# Inspect setup.json and record admission before scoring.
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
