# F443 · Repeat the summed-key tree on different stories

**The short-gap replication passed. The 96-subword test also
passed, with a narrow missing-source margin.**
[Plan](../tasks/00431-subword-repfold.md)
· [Gates](../tasks/00431-subword-repfold.json)
· [Panel](../dev/repfold_panel.py)
· [Index](../dev/timefold_index.py)
· [Study](../dev/subword_repfold.py)
· [Scoring](../dev/repfold_probe.py)
· [Tests](../dev/test_subword_repfold.py)
· [CPU audit](../dev/audit443.py)
· Source `03988700` · `exp/00443`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00443/001_repfold/verified.json)

**The combined passage keys helped on both open story panels.**
On the alternate stories, the reader chose the true passage in
3,183 out of 7,680 short trials with the summed hierarchy, up
from 2,575 with the later half alone. Savings increased by
.004894 bits per new subword. The total improvement at gap 96
was .004742 bits on 1,396 eligible stories. Its missing-source
guard was sensitive to excluding the last partial batches.

## What changed and what stayed fixed

[F439](../00439-subword-timefold/README.md) found that searching
an earlier passage by the sum of both half keys improved prediction.
We repeated the fixed methods on different open stories from
[F376](../00376-subword-width/README.md). Their documents are
disjoint from the earlier test. These are **reused development
examples**. F376 studied them with shorter records. [F432](../00432-subword-neighbor/README.md)
used searches here to set a median for an uncertainty switch
without observing their forecast costs. The switch plays no role
in this test.

Each story gives 96 observed subwords followed by 32 targets.
Search both 24,576-record banks. One contains the earlier
128-subword passage, the other lacks it. All records have both
halves from the same story. Keep the original randomized order
and 22,656 distractor documents in both banks.

* **Wide** stores the key of each record's final 64 subwords,
  called its anchor. Build the hierarchy on these keys.
* **Fold** keeps Wide's hierarchy. Change just the 192 final
  scores by storing the sum of each half's unit key, keeping the
  magnitude. One dot product approximates the sum of two cosines.
* **Regroup** uses the same final scores. Build a new hierarchy on
  the directions of those sums. This changes which 192 records
  get scored.

Use F370 Random at 4,096 updates for keys and the F258 Dense
reader. Price two anchors on the observed text. Decide which
passage to use before revealing any target. Predict from both
a recent-only view and a view with the selected 128 earlier
subwords plus the same recent text. Start the retrieved view at
75% if accepted, 6.25% otherwise. Update only after each true
answer. Every arm uses 1,022 internal scores, 192 passage scores
and 1,302 logical reader positions. All charge 16,875,008 bytes
per bank including exact text. The sum requires both half encodings
during construction. No timing comparison on this shared GPU.

## How the longer test works

Hide 0 or 32 subwords between the earlier record and the observed
query for **all 3,840 stories**. For a gap of 96 recover another
64 subwords before the original saved window, within one document,
while keeping query and target words identical.

Exactly **1,396** measured stories have enough earlier text. Seven
hundred belong to the first bank, 696 to the second. Their full
extended windows contain no blank paragraph breaks. Keep other
active passages at their gap-32 contents as distractors. Exclude
the ineligible queries from the longer test. Do not compare
unmatched pooled numbers across gap lengths. Even within this
subset the other sources can change, and the eligible stories
may be longer or have later questions. Hold all eligible stories
together across gaps in the uncertainty estimates.

## Prediction results

Counts are out of 7,680 source-present trials for pooled short
gaps, 3,840 per short gap, and 1,396 per gap on the eligible
subset. Reached counts the true record among 192 comparisons.
Finalist counts it among two choices. Winner counts it after
pricing. Saved bits per new subword use the query alone as
reference. The missing bank has the same number of trials.

| Stories | Gap | Search | Reached | Finalist | Winner | Present savings | Missing savings |
|---|---|---|---:|---:|---:|---:|---:|
| All | 0 + 32 | Wide | 4,430 | 2,619 | 2,575 | +0.032554 | +0.002256 |
| All | 0 + 32 | Fold | 4,430 | 2,946 | 2,890 | +0.034370 | +0.002405 |
| All | 0 + 32 | Regroup | 5,264 | 3,245 | 3,183 | +0.037449 | +0.002583 |
| All | 0 | Wide | 2,249 | 1,346 | 1,346 | +0.035917 | +0.002077 |
| All | 0 | Fold | 2,249 | 1,482 | 1,482 | +0.036988 | +0.002101 |
| All | 0 | Regroup | 2,651 | 1,629 | 1,629 | +0.039748 | +0.002349 |
| All | 32 | Wide | 2,181 | 1,273 | 1,229 | +0.029191 | +0.002434 |
| All | 32 | Fold | 2,181 | 1,464 | 1,408 | +0.031751 | +0.002709 |
| All | 32 | Regroup | 2,613 | 1,616 | 1,554 | +0.035149 | +0.002817 |
| Eligible | 0 | Wide | 776 | 452 | 452 | +0.032153 | +0.001799 |
| Eligible | 0 | Fold | 776 | 492 | 492 | +0.032927 | +0.002017 |
| Eligible | 0 | Regroup | 932 | 545 | 545 | +0.036458 | +0.002198 |
| Eligible | 32 | Wide | 779 | 435 | 424 | +0.027543 | +0.002444 |
| Eligible | 32 | Fold | 779 | 501 | 486 | +0.029156 | +0.002867 |
| Eligible | 32 | Regroup | 930 | 547 | 527 | +0.031976 | +0.003301 |
| Eligible | 96 | Wide | 749 | 419 | 398 | +0.023572 | +0.002106 |
| Eligible | 96 | Fold | 749 | 477 | 448 | +0.025731 | +0.002487 |
| Eligible | 96 | Regroup | 922 | 548 | 513 | +0.028314 | +0.002430 |

Costs in bits per subword when the reader is given just the
query or the 128-ID source at its true address. No hidden or
future words are supplied.

| Stories | Gap | Recent | True source | Difference |
|---|---|---:|---:|---:|
| All | 0 | 2.443361 | 2.328613 | 0.114748 |
| All | 32 | 2.443361 | 2.328030 | 0.115330 |
| Eligible | 0 | 2.439826 | 2.327155 | 0.112671 |
| Eligible | 32 | 2.439826 | 2.330732 | 0.109094 |
| Eligible | 96 | 2.439843 | 2.334090 | 0.105753 |

## Paired decisions

Positive values favor the first method. The differences below
are bits saved per new subword. Each interval uses 5,000
paired resamples of whole stories, with seed 4431 for all
short cases or 4432 for the eligible stories, holding both
gaps and banks together where applicable.

| Set | Difference | Source present [95% interval] | Missing [95% interval] |
|---|---|---:|---:|
| All short | Fold − Wide | +0.001815 [+0.000478, +0.003151] | +0.000149 [-0.000374, +0.000707] |
| All short | Regroup − Fold | +0.003079 [+0.001708, +0.004500] | +0.000178 [-0.000263, +0.000612] |
| All short | Regroup − Wide | +0.004894 [+0.003021, +0.006740] | +0.000327 [-0.000263, +0.000958] |
| Eligible short | Fold − Wide | +0.001194 [-0.001290, +0.003576] | +0.000320 [-0.000618, +0.001256] |
| Eligible short | Regroup − Fold | +0.003175 [+0.000745, +0.005787] | +0.000307 [-0.000464, +0.001084] |
| Eligible short | Regroup − Wide | +0.004369 [+0.001121, +0.007666] | +0.000627 [-0.000432, +0.001659] |
| Eligible long | Fold − Wide | +0.002159 [-0.000816, +0.005276] | +0.000381 [-0.000785, +0.001524] |
| Eligible long | Regroup − Fold | +0.002583 [-0.001109, +0.006420] | -0.000057 [-0.000992, +0.000945] |
| Eligible long | Regroup − Wide | +0.004742 [+0.000631, +0.008840] | +0.000324 [-0.000930, +0.001591] |

The preregistered tests are **Fold over Wide and Regroup over
Fold on all short cases**, plus **Regroup over Wide at gap 96**
as a separate test. Each needs at least .001 bits gained when
the source is present with a positive lower bound. Missing-source
savings over Recent and over the alternative both have to exceed
−.001 including lower bounds. Finalist coverage must stay within
one percentage point or better at each relevant gap, including
lower bounds. Other contrasts are descriptive.

| Registered comparison | Missing savings over Recent [95% interval] | Result |
|---|---:|---|
| Short Fold − Wide | +0.002405 [+0.001809, +0.003066] | Success |
| Short Regroup − Fold | +0.002583 [+0.001956, +0.003259] | Success |
| Long Regroup − Wide | +0.002430 [+0.001082, +0.003975] | Success |

Finalist coverage differences in percentage points. Added and lost
counts are changes for individual stories with their source present.

| Gap | Difference | Finalist change [95% interval] | Added / lost finalists | Added / lost winners |
|---|---|---:|---:|---:|
| 0 | Fold − Wide | +3.54 [+2.40, +4.71] | 330 / 194 | 330 / 194 |
| 0 | Regroup − Fold | +3.83 [+2.58, +5.08] | 359 / 212 | 359 / 212 |
| 0 | Regroup − Wide | +7.37 [+5.78, +8.96] | 619 / 336 | 619 / 336 |
| 32 | Fold − Wide | +4.97 [+3.80, +6.17] | 357 / 166 | 357 / 178 |
| 32 | Regroup − Fold | +3.96 [+2.76, +5.18] | 358 / 206 | 349 / 203 |
| 32 | Regroup − Wide | +8.93 [+7.37, +10.47] | 642 / 299 | 634 / 309 |
| 96 | Fold − Wide | +4.15 [+2.36, +5.95] | 112 / 54 | 110 / 60 |
| 96 | Regroup − Fold | +5.09 [+3.01, +7.16] | 145 / 74 | 140 / 75 |
| 96 | Regroup − Wide | +9.24 [+6.81, +11.75] | 236 / 107 | 225 / 110 |

Among the same 1,396 questions, the change in the advantage of
Regroup over Wide between the average short case and gap 96 was
+0.000373 [-0.004423, +0.005354] bits per
subword. This compares paired questions with the longer result
minus the average of the shorter results.

Both changes helped on the pooled short cases. Changing the ranking
added 327 true finalists with identical visited sets. Rebuilding
the hierarchy reached 834 more sources and added 299 more
finalists, net. At gap 96 Regroup chose the source in 513 trials
against Wide's 398. True sources among the two finalists stayed
near 545–548 of the same 1,396 stories across gaps. The reader
chose all 545 of them at gap 0 and 513 of 548 at gap 96.

The long test supports the combined change. It leaves uncertain
how much the individual changes contributed at that distance
and whether their advantage varies with the interruption. The
interval for the difference across distances spans zero.

### A sensitivity check on the last partial batches

Each 96-gap bank used 1,396 queries, ending with a partial
batch of 20 after 43 full batches of 32. We noticed a difference
in the Recent cost despite identical words. Comparing each
story's Recent forecasts with the same text at gap 0 showed
differences only in those final 20 rows in each bank, consistent
with a GPU batch-shape effect. The rows cover 39 distinct
stories. All searches use the same Recent forecast within a
trial. The long-gap cost shown above uses the source-present
member of each pair. Its missing counterpart was 2.439837.

The **registered result retains all stories**. For a descriptive
check, remove those 39 stories on both sides and repeat the
same 5,000 paired draws at seed 4432 over the remaining 1,357
in original story order. Regroup over Wide gained .004955
[.000898, .008950] with the source. The missing-source difference
was .000253 [−.001032, .001524]. Its lower bound now falls
just below −.001, versus −.000930 on the full sample. Changing
the sample also changes the evidence. This cannot isolate the
numerical effect itself. The next control should pad the final
batches and keep all 1,396 stories.

The check can be reproduced from the archived arrays in
`001_repfold` with the following calculation.

```python
import numpy as np

source = np.load("sources.npz")
trial = np.load("table96.npz")
tail = [q[source["eligible"][q]][1376:] for q in source["query"]]
keep = ~np.isin(trial["asked"][0], np.concatenate(tail))
draw = np.random.default_rng(4432).integers(1357, size=(5000, 1357))
for d in (trial["Regroup"] - trial["Wide"])[:, keep]:
    print(d.mean(), np.percentile(d[draw].mean(1), [2.5, 97.5]))
```

## Setup and reproduction

The original setup on an RTX 3090 stopped **before admission**.
The first 256 archived Recent forecasts had a mean absolute
per-token difference of .014367 bits against the .01 limit,
despite a signed mean difference of only −.000273 and exact
matches on all 512 key vectors. The [blocked setup log](/home/user/data/research/llm-fundamentals/exp_00443/blocked-3090/preflight.log)
is preserved. The check stopped there, before the second forecast
control. All reported comparisons use the original RTX 4090 and
unchanged tolerances. The 512 key vectors, 256 Recent predictions
and 256 forecasts supplied with their 64-ID anchors matched the
archived values exactly on that device.

On separate F376 pilot windows, providing the 128-ID source had
to save at least .02 bits over recent text and over rotating that
source by one question.

| Gap | Cases | Recent | Correct source | Rotated |
|---|---:|---:|---:|---:|
| 0 | 256 | 2.348351 | 2.236235 | 2.462438 |
| 32 | 256 | 2.348351 | 2.232814 | 2.473813 |
| 96 | 86 | 2.268587 | 2.159307 | 2.405998 |

Use [the Makefile](Makefile) with F439, F376 and the other
verified dependencies in `DATA`. Keep the original TinyStories
data47 shard available. Set a fresh `OUT`. Run
`make test preflight`, check the recorded gates, then `make run verify`.
No training or closed exam access.

All source paths, gap masking and paired bank checks passed.
Opening every leaf matched exhaustive scoring on both types
of tree. Altering later targets left the first predicted cost
unchanged. Fresh replay reproduced all arrays. The CPU audit
reconstructed the extended windows, key directions, both
hierarchies, rankings, final mixtures, counts, paired intervals
and decisions.
