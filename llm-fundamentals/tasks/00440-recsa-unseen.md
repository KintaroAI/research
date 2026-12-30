# F452 · Does relative trust transfer to other interruption layouts?

[F450](../00450-recsa-near/README.md) found a promising blend on
128 familiar questions. Its advantage over averaging was uncertain.
Repeat on all 384 F258 story pairs outside F431. Every pair has
already been used in the intact development tests. These interruptions
and summaries of those interruptions are new. This is a check of
the method on different material within development. No closed exam.

## Change the questions

Use all remaining edits in F258 order. The input audit found 384
different source documents, all 768 names covered by the existing
F441 mask and 60–433 tokens from mention to question. Hold the
4,096 and 16,384 lengths and the Before versus Between contrast.
For each story pick a sentence break uniformly from breaks at least
24 tokens after the mention and leaving at least 32 visible tokens
before scoring, using F431 punctuation logic. Otherwise sample an
integer split uniformly in that range. Seed 4521. Insert contiguous
unrelated F257 training text from offset 360 million, assigning a
distinct 15,360-ID slice per pair and reusing its prefix at 4K.
Use the same filler in the two versions and both placements. Report
the fallback count. A single placement cannot be used to choose the
gate. Report every case.

## Frozen methods

* Use the same F441 locator, frozen F420 reader and F445 Recent
  and Copy inputs. Include Single and copying the wrong location as
  controls. Shift the selected candidate by half of that story's
  remote set for Wrong. The gate cannot use either answer.
* Score **Relative** using best near versus best remote cosine
  and temperature .07. Compare the same hard choice Local,
  averaging the two distributions equally and shifting the Relative
  gate by 192 stories within placement. The displaced weights require
  a panel. They are diagnostic only.
* **Bounded** uses the [F444](../00444-recsa-index/README.md)
  Group tree, width eight, to choose the remote word before scoring
  its relevance. Use the same relative blend with recent candidates.
  Record remote dot products, retrieval hits and exact answers.
  Keep near search fixed. Count embedding work separately.
* Do not change prompts, hyperparameters, or any parameters.
  Use complete four-sequence reader batches. All text costs are
  base two and all mixture weights apply to the entire vocabulary.

## Interpretation and controls

Primary Relative safety follows F450. At both lengths retain 90%
of Recent on intact stories and 90% of Copy on interrupted stories.
At 4K require 30 more intact wins than Copy and 30 more interrupted
wins than a mixture of Recent and Wrong. Require positive paired
lower bounds on these contrasts. For added value, require 15 more
combined intact and interrupted wins over each of Equal and the
displaced soft blend at 4K, with positive paired lower bounds.
These scale the F450 criteria to three times as many stories.
Report the two claims separately. Repeat for Bounded. Additionally,
check whether Bounded spends at most a quarter of exhaustive
remote comparisons at 16K while retaining 90% of Relative wins in
both placements at that length. No efficiency claim for the entire
reader or for constructing the tree online.

For each interval draw 5,000 complete story pairs with replacement,
seed 4412, keeping placements together. A point miss is negative
and only an interval miss is inconclusive. No scan of thresholds.
Report retained wins separately from address counts.

Require all prior digests, F450 agreement on four placement
mixtures and a replay of F445 short reader rows in their original
batches. Check name isolation including all 768 edits, mutation
of hidden answers, distinct filler and exact input histories.
Confirm full-beam fidelity and the comparison cap, plus fixed
probability and verdict examples. Save the rankings, absolute
positions, gate weights, observed views and vocabulary scores of
both alternatives. Require exact fresh-process replay. Audit
inputs, ranks, comparisons, probabilities and decisions on CPU.
Stop for failed gates, nonfinite values, mismatches or timeout.
