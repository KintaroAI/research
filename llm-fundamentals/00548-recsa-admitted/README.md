# F548 · Let search decide which questions can train the final comparison

**Passed recovery and both exact-cosine tests.**
[Plan](../tasks/00536-recsa-admitted.md) · [Checks](../tasks/00536-recsa-admitted.json)
· [Runner](../dev/recsa_admitted.py) · [Candidates](../dev/recsa_admitted_data.py)
· [Fits](../dev/recsa_admitted_fit.py) · [Results](../dev/recsa_admitted_result.py)
· [Tests](../dev/test_recsa_admitted.py) · [CPU checks](../dev/audit548_fit.py)
· [CPU replay](../dev/audit548.py) · Source `986466dc` · Tag `exp/00548`
· [Verified results](/home/user/data/research/llm-fundamentals/exp_00548/001_admitted/verified.json)

A small model trained on **naturally retrieved sources** selected
the right passage first in 1,023 of 3,072 Rare cases. The same
model trained with the true record always inserted got **two**.
On the content tree the change lifted first choices from 751
to 1,138. Both gains survived the harder comparison to exact
cosine on identical candidates. The experiment measures addresses.
The effect on next-word prediction is still open.

## How inserting the answer creates a shortcut

[F545](../00545-recsa-interaction/README.md) always added the
true passage beside 15 strong competitors. If search missed the
source, that passage had a weaker score than all the others.
A learner could exploit this property. We tested that account
without changing the model, features or candidate count.

Use all [F540](../00540-recsa-canopy/README.md) training records
as the bank. Each example gives 128 subwords, skips 96 and asks
with 96. Score every query against all 49,152 records, retaining
the 16 highest dot products. Use a unit query and a folded key
that retains its magnitude, as in F545. Only now check if the
real source made the list. This admitted 26,442 training
queries, 53.8%, and 4,357 of 6,144 in the separate validation
bank. No ties occurred at either 16th-place boundary.

**Found** trains only on admitted queries. Every candidate set
was identical to F545's set for that query. **Forced** takes
a uniform sample of 26,442 original F545 training examples,
including those with an inserted source. Both use the original
shuffled positions. No rank, address, slot, availability label
or other question metadata enters a score.

| Training rows | True last by mining dot | True last by cosine | True first by cosine |
|---|---:|---:|---:|
| Forced /26,442 | 12,443 | 9,489 | 7,297 |
| Found /26,442 | 401 | 135 | 13,448 |

**On Rare, Forced chose one of the lowest four cosines on 6,020
of 6,144 queries. Found did so once.** These counts include both
present and missing sources. On Fold the count fell from 855 to
142. This reversal supports the shortcut explanation. The two
training sets share 14,201 questions. Changing eligibility also
changes which examples and levels of difficulty are represented.
Restricting both arms to the same admitted questions would give
identical training sets.

## Original and learned rankings on the same 16

Use [F478](../00478-subword-lexbank/README.md)'s two open banks.
Each question has a source in one. Use both banks in retrieval
and count address hits on the 3,072 source-present trials.
Fold retains F545's 16 highest-scoring records from the 192
reached by F540's mean tree. Rare uses the first 16 from literal
search. At most 1,487 and 1,293 sources respectively occur in
these lists. No method may add a candidate.

Combine uses four cosine features and 16 shared-word and adjacent
pair features. Signal keeps only the cosines. Words keeps only
the word comparisons. Exchange uses Combine with a different
question for its word features and the original key features.
The original orders are the magnitude-preserving Fold score
and RareKeys. Exact uses FP64 cosine, with the same aggregate
counts as F545's FP32 cosine on these lists.

| Choice rule | Fold first | Fold top 2 | Fold top 8 | Rare first | Rare top 2 | Rare top 8 |
|---|---:|---:|---:|---:|---:|---:|
| Original order | 745 | 977 | 1,314 | 587 | 1,052 | 1,232 |
| Exact cosine | 907 | 1,107 | 1,384 | 927 | 1,094 | 1,270 |
| Simple overlap | 828 | 1,057 | 1,404 | 465 | 623 | 1,015 |
| F545 full fit Combine | 755 | 944 | 1,274 | 2 | 4 | 67 |
| Forced Combine | 751 | 947 | 1,292 | 2 | 4 | 64 |
| Forced Signal | 431 | 584 | 983 | 0 | 2 | 45 |
| Forced Words | 914 | 1,127 | 1,433 | 647 | 820 | 1,140 |
| Forced Exchange | 75 | 145 | 474 | 0 | 2 | 28 |
| Found Signal | 944 | 1,137 | 1,404 | 938 | 1,106 | 1,274 |
| Found Words | 1,003 | 1,180 | 1,435 | 764 | 944 | 1,212 |
| Found Exchange | 733 | 946 | 1,356 | 845 | 1,049 | 1,257 |
| **Found Combine** | **1,138** | **1,302** | **1,449** | **1,023** | **1,157** | **1,282** |

## Paired gains

| Found Combine versus | First [95%] | New / lost first | Top 2 [95%] | New / lost top 2 |
|---|---:|---:|---:|---:|
| Fold Forced | +387 [346, 428] | 432 / 45 | +355 [316, 393] | 390 / 35 |
| Fold Exact | +231 [195, 269] | 306 / 75 | +195 [165, 227] | 231 / 36 |
| Rare Forced | +1,021 [972, 1,072] | 1,022 / 1 | +1,153 [1,102, 1,206] | 1,156 / 3 |
| Rare Exact | +96 [71, 122] | 135 / 39 | +63 [43, 84] | 85 / 22 |

The Rare rescue exceeded the thresholds of 700 first and 800
top-two gains over Forced. It retained more than 90% of cosine's
aggregate counts, cut bottom-quartile selections by 98 percentage
points and protected Fold. Both panels passed the separate
requirement of at least 30 extra first and top-two hits over
Exact. The original F545 thresholds also passed with Found,
including 405 [364, 447] extra first hits over Fold Exchange
and 105 [79, 132] additional pairs containing the target over
RareKeys. Forced failed both original tests. Intervals use
5,000 paired draws of whole questions stratified by shard,
seed 5454.

## Fit, costs and limits

Each 32-unit comparator used exactly 3,072 updates of 256
examples. Both arms used matching initialization, optimizer
and row-index schedules. Each standardized its training inputs
separately. Select the best post-initial checkpoint on the same
4,357 admitted validation examples. Details and stopping rules
are in the plan.

| Fit | Selected step | Validation loss in nats | Validation first |
|---|---:|---:|---:|
| Forced Combine | 192 | 2.110 | 1,778 |
| Forced Signal | 192 | 3.504 | 743 |
| Forced Words | 192 | 1.119 | 3,008 |
| Found Combine | 3,072 | .721 | 3,407 |
| Found Signal | 768 | 1.344 | 2,670 |
| Found Words | 3,072 | .889 | 3,193 |

At the same terminal step, Combine still got 1,138 versus 735
first hits on Fold and 1,023 versus one on Rare. Terminal Signal
got 945 versus 470 on Fold and 934 versus zero on Rare.

Mining cost 2,453,667,840 query-record scores offline. Fold
search costs 1,342 comparisons per query, Rare retains its own
literal search costs. Combine adds 16 raw 128-token records
(4,096 bytes at two bytes per ID), each record's folded vector
and two half vectors, exact term comparisons and 16 scores
from a 705-parameter model. This tests whether the signal is
useful. It does not demonstrate a speed gain.

Use the [Makefile](Makefile) on the RTX 4090 with a fresh OUT.
Run `make test preflight`, inspect and admit, then `make run verify`.
Checks reproduced F545 training and deployment features, candidates,
scores and the original collapse. Fresh training reproduced all six
traces, checkpoints, validation results and rankings. CPU checks
reconstructed membership against exhaustive FP64 scores, checked
the held-out features, rescored finalists and verified decisions.
Both development suites passed.

This is one seed on previously studied open banks. Confirm frozen
Found on separate documents. Compare actual continuation loss with
and without a source, holding the candidate lists and reader fixed.
The closed exam remained sealed.
