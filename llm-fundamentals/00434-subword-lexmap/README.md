# F434 · Can a dictionary repair a frozen listener?

**Partial recovery. The primary test failed.**
· [Plan](../tasks/00422-subword-lexmap.md)
· [Gates](../tasks/00422-subword-lexmap.json)
· [Study](../dev/subword_lexmap.py)
· [Matching](../dev/lexmap_match.py)
· [Scoring](../dev/lexmap_score.py)
· [Tests](../dev/test_subword_lexmap.py)
· [CPU audit](../dev/audit434.py)
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00434/001_lexmap/verified.json)

From 2,048 known subword pairs, **ridge regression removed
64.39% and 70.27%** of the excess prediction cost when the writer changed.
It identified only 3.14% and 4.39% of unfamiliar subwords.
A rotation or reflection did better, identifying **17.66% and
18.20%**. Both methods missed the required 80% recovery.
Inferring pairs from neighborhood geometry did worse than simply
sending a constant in place of the earlier summary.

## What has to cross between models?

[F428](../00428-subword-peer/README.md) trained two TinyStories
language models with different initial weights but identical
training text and order. A reads B means B wrote the message
and A makes the predictions. Keep the reader and its original
adapter frozen. Take the writer's mean of the first 15 subword
embeddings with F428's scale, stored as a 256-component FP16
vector. Apply a fitted affine map to that one vector in FP64,
round to FP16 and supply the final literal through the reader's
own table. The adapter converts the pair to two positions.
Predict eight new subwords on each of 8,192 open stories,
revealing each true subword after scoring.

Fit only on embedding rows. No paired sentences or updates to
model weights. Score the same 7,952 subwords excluded from the
largest short dictionary against all 10,000 candidates. The two
references marked * use all rows for fitting, so even these
7,952 were seen. Percentages for lexical matching concern word
types. Prediction costs average actual occurrences. Lower bits
are better.

## Dictionary size and recovery

| Mapping | A reads B, bits | B reads A, bits | A top 1 / top 10, % | B top 1 / top 10, % |
|---|---:|---:|---:|---:|
| Own | 3.7891 | 3.7837 | — | — |
| Swap | 5.3389 | 5.2464 | 0.00 / 0.08 | 0.03 / 0.13 |
| Adapted | 3.7954 | 3.8007 | — | — |
| Constant | 4.5698 | 4.5556 | 0.00 / 0.11 | 0.01 / 0.06 |
| Wrong | 5.2748 | 5.8334 | 0.03 / 0.09 | 0.01 / 0.08 |
| Shift | 5.9030 | 5.9811 | 0.01 / 0.04 | 0.00 / 0.04 |
| Shape | 4.9267 | 4.9421 | 0.80 / 3.70 | 0.72 / 3.75 |
| Refine | 4.7701 | 4.7825 | 0.77 / 2.73 | 0.69 / 3.17 |
| Ridge 32 | 5.1532 | 5.2446 | 0.33 / 2.73 | 0.20 / 2.92 |
| Ridge 128 | 4.8794 | 4.8770 | 0.30 / 3.60 | 0.47 / 4.31 |
| Ridge 256 | 4.9162 | 4.7997 | 0.47 / 4.78 | 0.58 / 5.41 |
| Ridge 512 | 4.7737 | 4.6269 | 1.45 / 6.90 | 1.33 / 7.97 |
| Ridge 1024 | 4.5366 | 4.3575 | 2.16 / 8.17 | 2.90 / 10.92 |
| Ridge 2048 | 4.3410 | 4.2185 | 3.14 / 10.05 | 4.39 / 13.19 |
| Ridge 10,000* | 4.0576 | 3.9910 | 7.13 / 16.27 | 9.05 / 20.45 |
| Orthogonal 512 | 4.8578 | 4.8209 | 3.22 / 12.27 | 3.42 / 12.59 |
| Orthogonal 1024 | 4.5154 | 4.3716 | 8.84 / 20.45 | 9.54 / 22.60 |
| Orthogonal 2048 | 4.2417 | 4.1667 | 17.66 / 31.83 | 18.20 / 32.46 |
| Orthogonal 10,000* | 3.9456 | 3.9225 | 34.88 / 47.98 | 34.47 / 48.40 |

Own and Swap use each listener's original adapter with its
native or foreign mean. Adapted is F428's fitted interface
for that foreign mean, trained on 262,144 examples four times.
Wrong shifts the 2,048 recipient labels by 1,024 rows before
ridge. Shift adjusts the mean of the two vocabularies.
Constant always supplies the average recipient summary from
4,096 training examples. That alone removes 49.62% and 47.23%
of the cost penalty of Swap, a substantial gain with no
story-specific information in that slot.

Ridge and Orthogonal use [F409](../00409-subword-keymap/README.md)'s
centered fits with an offset. Ridge adds 1% of average scatter to
each diagonal. Orthogonal preserves distances. With 2,048 pairs it
recovered 70.79% and 73.82% of the penalty. Even with all 10,000
pairs Orthogonal cost 0.1502 and 0.1218 extra bits over Adapted,
despite knowing every correspondence. Each stored FP64 affine map
takes 526,336 bytes. A new F428 adapter uses 526,336 parameters,
2,105,344 bytes at FP32. An affine map needs the original adapter
too.

## What did the primary candidate recover?

Savings per predicted subword for Ridge with 2,048 pairs.
Brackets give paired 95% intervals over 5,000 story resamples.
Excess measures savings over Swap minus 80% of the savings
needed to reach Own.

| Measure | A reads B | B reads A |
|---|---:|---:|
| Against Swap | 0.9978 [0.9798, 1.0158] | 1.0279 [1.0085, 1.0475] |
| Against Constant | 0.2288 [0.2160, 0.2417] | 0.3371 [0.3250, 0.3490] |
| Against Wrong | 0.9338 [0.9159, 0.9522] | 1.6149 [1.5929, 1.6368] |
| Against Shift | 1.5620 [1.5400, 1.5845] | 1.7626 [1.7402, 1.7854] |
| Against Swap, no dictionary words | 0.8873 [0.8005, 0.9753] | 0.8675 [0.7799, 0.9577] |
| Excess | −0.2420 [−0.2533, −0.2303] | −0.1423 [−0.1526, −0.1315] |

All three control comparisons cleared 0.02 bits with positive
lower bounds. The 391 stories whose pooled 15 subwords included
no dictionary entry also showed reliable gains over Swap. The
final literal or targets can include dictionary entries.
The primary missed both the 10% lexical and 80% recovery
thresholds. The secondary Orthogonal fit cleared the lexical
threshold but missed recovery by 0.1427 [0.1318, 0.1531] and
0.0904 [0.0804, 0.1004] bits.

## Can the model infer its own dictionary?

Shape received two independently shuffled tables. It compared
each word's distribution of cosine similarities, took mutual
nearest descriptors and fit an orthogonal map. Refine repeated
the matching four times in mapped word space. The matching
search is quadratic in vocabulary size. Counts show correct
matches among all proposed pairs, using the labels only
after fitting.

| Direction | Initial | Round 1 | Round 2 | Round 3 | Round 4 |
|---|---:|---:|---:|---:|---:|
| A reads B | 43/2627 | 40/371 | 44/347 | 46/346 | 46/344 |
| B reads A | 43/2627 | 39/373 | 41/343 | 43/340 | 44/339 |

Refinement retained a small set with better precision while
barely increasing the number of correct matches. Neither final
map got 1% of the held vocabulary right. Refine cost 0.2003
[0.1858, 0.2150] and 0.2269 [0.2120, 0.2418] more bits than
Constant. The scale factors came from the same training
distribution. Both readers used one tokenizer, corpus and
training order. Vocabulary identification here cannot establish
translation between languages. For a useful message, train
the writer for continuation and reconstruction, then judge a
different reader against a simple embedding average.

## Reproduce

Use source `09215b80` with the F428 archive and its inputs.
Choose a fresh OUT on an RTX 4090. Run `make test preflight`,
check admission, then `make run verify`. Five CPU tests and
all qualification checks passed. Both original adapters
reproduced their own and swapped prediction arrays. The
unsupervised matcher recovered at least 99% of a scrambled
isometric vocabulary, and a deliberately mispaired fit got
less than 10%. Each fit on real tables had at least 339
reciprocal matches. An initial synthetic test caught extra
descriptive comparisons in the decision gate. We restricted
the gate to the planned comparisons before qualification.

Fresh-process recomputation reproduced every map and forecast.
The CPU audit checked all held-out lexical ranks, sampled
logits, costs, fits, subgroup counts, intervals and decisions.
Both development suites passed. The closed exam stayed sealed.
