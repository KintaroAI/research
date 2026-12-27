# F00054 · A tree after continued learning

**Complete · 2026-12-27** · [Plan](../tasks/00041-tree-after-learning.md) · [Code](../dev/tree_after_learning.py) · [Makefile](Makefile)

**The second Transformer still helped.** Giving both systems the same frozen
tree reduced the pair’s lead by about 82%. The remaining advantage was 0.02096
bits per character with Shakespeare learned first and 0.02841 with stories
first. The pair gained on every probe, most on the source learned first.

[Inspect the rows and predictions](/home/user/data/research/llm-fundamentals/exp_00054/comparison.html) · [Scores](/home/user/data/research/llm-fundamentals/exp_00054/summary.json) · [Independent checks](/home/user/data/research/llm-fundamentals/exp_00054/audit.json)

## Same memory, different learners

Freeze the final [F00053](../00053-long-absence/README.md) checkpoints,
after the 6,656 novel excerpts and eight return visits. **Single** is the
Live branch from Fixed, which always received the update. **Pair** is
Winner, whose two branches competed for each update. Neither changes
weights here.

**Tree** uses [F00048](../00048-suffix-tree/README.md)'s pooled counts of
the original training passages with [F00049](../00049-cautious-branches/README.md)'s
smoothing. It gives the shorter prediction weight eight times the number
of distinct answers to an ending. The longest ending spans eight characters.
It already counted both original texts once. Continued learning and the
tests added no counts.

Following [F00052](../00052-share-predictions/README.md), mix 75% tree
probability with 25% of either neural forecast. For Pair, first combine
Winner's Live and Saved distributions. The filter starts at equal weights
on each probe, updates from earlier answers and allows a 1/256 chance of
changing branches after every answer. The same rule applies across rows.
There are no source labels in prediction.

## Results on the same 27 characters

S is Tiny Shakespeare and G is GPT-4 TinyStories. SG learned S first
and GS learned G first. Original uses the original open tests and Later
uses [F00040](../00040-short-returns/README.md)'s additional held-out
passages. All scores are bits per character with lowercase letters and
space as possible answers. Lower is better. Savings compare Tree + pair
against Tree + single. Each probe counts equally in the mean.

| History and test | Tree | Single | Pair | Tree + single | Tree + pair | Savings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SG · Original S | 2.36299 | 2.68172 | 2.47390 | 2.26230 | 2.22376 | 0.03854 |
| SG · Original G | 1.40758 | 1.83285 | 1.80142 | 1.42804 | 1.42303 | 0.00501 |
| SG · Later S | 2.28767 | 2.63134 | 2.42622 | 2.20777 | 2.17341 | 0.03436 |
| SG · Later G | 1.33315 | 1.76412 | 1.72827 | 1.35657 | 1.35065 | 0.00592 |
| **SG · Mean** | **1.84785** | **2.22751** | **2.10746** | **1.81367** | **1.79271** | **0.02096** |
| GS · Original S | 2.36299 | 2.51704 | 2.48775 | 2.23825 | 2.23019 | 0.00806 |
| GS · Original G | 1.40758 | 1.93784 | 1.66708 | 1.44818 | 1.40297 | 0.04521 |
| GS · Later S | 2.28767 | 2.46294 | 2.42669 | 2.18180 | 2.17078 | 0.01101 |
| GS · Later G | 1.33315 | 1.88727 | 1.58346 | 1.38078 | 1.33142 | 0.04936 |
| **GS · Mean** | **1.84785** | **2.20127** | **2.04125** | **1.81225** | **1.78384** | **0.02841** |

Before adding the tree, Pair saved 0.12005 in SG and 0.16003 in GS
against Single. With both systems using the tree, its gains still passed
the required 0.01 in each mean. No probe lost ground. For SG the two
largest savings were on S, 0.03854 and 0.03436. For GS they were on G,
0.04521 and 0.04936.

The filter assigned Saved an average 85.3–86.0% weight on S after SG,
and 90.5–92.6% on G after GS, on these matched positions. Winner's Saved
branch had taken 291 updates in SG and 268 in GS after creation. It began
from an average of the earlier model. Its performance reflects that history
as well as the later updates.

## Is either mixture worth adding to the tree?

* **Tree + pair passed.** It saved 0.05514 and 0.06401 on the SG and GS
  means against the tree alone. In SG, adding the pair cost 0.01544 and
  0.01750 on the story probes. Both remained within the 0.02 limit.
* **Tree + single missed four limits.** Its means improved by 0.03418 and
  0.03560, clearing 0.02. The original and later G probes cost 0.02046
  and 0.02342 in SG and 0.04059 and 0.04763 in GS. Each exceeded the
  allowed 0.02 cost.

| Forecast | Transformer evaluations per target | Tree forecasts | Prediction storage |
|---|---:|---:|---:|
| Tree | 0 | 1 | 37.04 MiB |
| Single | 1 | 0 | 2.14 MiB |
| Pair | 2 | 0 | 4.29 MiB |
| Tree + single | 1 | 1 | 39.18 MiB |
| Tree + pair | 2 | 1 | 41.33 MiB |

The pair requires a second neural forecast on every target. Each tree
forecast uses ending lengths zero through eight. Storage covers float32
weights and packed counts, excluding working memory and optimizer state.
These are prediction costs. We did not time deployment.

## Native and matched controls

Each real row contains 129 characters and 128 next-character predictions.
The neural models see exactly the original F00053 row prefixes. To give the
tree eight preceding characters, score targets 8 through 128 within every
row. The filter still observes the first seven answers before it scores
target eight. No tree or Transformer input crosses a row boundary. Original
tests retain 61,952 of 65,536 targets each and later tests retain 30,976 of
32,768.

The first table reproduces the original full rows. The second uses only
the matched targets. For 256 we keep the native byte probabilities. For 27
we renormalize each model's logits over the allowed alphabet and recompute
the pair's causal weights. Changing the alphabet affected the reported
single and pair scores by less than 0.00009 on either mask.

### All 128 targets per row

| History and test | Single 256 | Pair 256 | Single 27 | Pair 27 |
| --- | ---: | ---: | ---: | ---: |
| SG · Original S | 2.6940722 | 2.4892305 | 2.6940283 | 2.4891859 |
| SG · Original G | 1.8544476 | 1.8231571 | 1.8544336 | 1.8231192 |
| SG · Later S | 2.6400082 | 2.4386476 | 2.6399710 | 2.4385780 |
| SG · Later G | 1.7895726 | 1.7540158 | 1.7895535 | 1.7539705 |
| GS · Original S | 2.5307152 | 2.5010807 | 2.5307028 | 2.5010639 |
| GS · Original G | 1.9608465 | 1.6944239 | 1.9608286 | 1.6943773 |
| GS · Later S | 2.4734826 | 2.4384364 | 2.4734669 | 2.4383516 |
| GS · Later G | 1.9126800 | 1.6141252 | 1.9126565 | 1.6140930 |

### Matched 121 targets per row

| History and test | Single 256 | Pair 256 | Single 27 | Pair 27 |
| --- | ---: | ---: | ---: | ---: |
| SG · Original S | 2.6817698 | 2.4739485 | 2.6817239 | 2.4739020 |
| SG · Original G | 1.8328643 | 1.8014625 | 1.8328499 | 1.8014238 |
| SG · Later S | 2.6313807 | 2.4262931 | 2.6313419 | 2.4262246 |
| SG · Later G | 1.7641351 | 1.7283206 | 1.7641152 | 1.7282734 |
| GS · Original S | 2.5170539 | 2.4877680 | 2.5170411 | 2.4877505 |
| GS · Original G | 1.9378558 | 1.6671300 | 1.9378370 | 1.6670826 |
| GS · Later S | 2.4629542 | 2.4267807 | 2.4629380 | 2.4266917 |
| GS · Later G | 1.8872990 | 1.5834970 | 1.8872742 | 1.5834630 |

## Limits and reproduction

This compares final systems after different training allocations. The
second predictor carries a copy of earlier knowledge, and the two Live
branches also received different updates. The experiment cannot isolate
the effect of extra computation alone. The same four open tests appear
in both orders. This is one training seed on familiar sources with a
fixed mixture weight. It leaves open how the tree should change during
continued learning.

Run `make test run verify page` here on CPU with the F00048, F00049 and
F00053 archives. All 17 tests passed. Checkpoint identities and clocks
matched. All 32 native per-model and pair means matched F00053 within
0.00000015 bits per character. The first verification process was
interrupted before finishing. A fresh full pass reproduced every saved
score digest, row summary and decision.

The [independent audit](../dev/check_tree_after_learning.py) counted
literal strings for every tree target. It checked 393,216 full-row
positions across the two orders and 371,712 matched positions. It also
checked prefix causality and probability normalization. Float64 neural
inference differed by less than 0.000087 bits on every individual forecast.
The separate probability calculation reproduced the selection weights
and mixture losses within 0.000000000001. The archive keeps row means
and first and last examples alongside the score digests. Browser checks
covered three widths, 40 chart views and all 1,936 example positions.
