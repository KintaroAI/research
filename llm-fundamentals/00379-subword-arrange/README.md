# F379 · Separate messages tell us the stage, links add information

**Passed on interrupted fragments** · [Plan](../tasks/00367-subword-arrange.md)
· [Head](../dev/arrange_head.py) · [Study](../dev/subword_arrange.py)
· [Tests](../dev/test_subword_arrange.py) · [Independent audit](../dev/audit379.py)

**A small reader sorted 1,445 of 8,192 interrupted stories exactly.**
It reached 17.64% with pair comparisons versus 13.31% using each
piece alone and 6.18% for the original next-and-previous predictor.
This comes with a weakness. When all four pieces touch, the original
predictor gets 56.63% and this reader only 15.10%. Both readers
can coexist on one frozen tree.

## Distinguish story position from a useful connection

Take [F354 Split](../00354-subword-relative/README.md) with all
weights frozen. Encode every 16-subword fragment independently as
two FP16 vectors with 512 numbers in total. Give **Stage** one
message at a time. It emits four scores for being first, second,
third or last. Sum the four assigned scores for each proposed order.
**Link** also emits one 64-coordinate query and key per piece.
For each neighboring pair add the earlier query's dot product
with the later key divided by eight. This adds 32,896 active
parameters to the 133,380 used by Stage. Both have the same
256-unit hidden layer. **Random** breaks the teaching signal by
assigning a different random target order to each training example.

For training, sample 262,144 distinct starts of 112 subwords
from F257. Keep pieces at offsets 0, 32, 64 and 96. Omit the
intervening words. Allow single newlines but reject blank lines.
Windows can overlap. Each reader makes four passes. Its only
supervision is the order of those pieces. The network has no
position input. It must choose among all 24 arrangements.
Chance is 4.17%. In this small test all plausible alternatives
to the source order still count as errors.

## Testing five placements

Use [F359](../00359-subword-ordering/README.md)'s 8,192 open
stories, with 6,291 eligible for the sentence opening heuristic.
At least 99.97% of individual messages decoded exactly in each
panel. All predictions below used the messages directly.

| Reader | Touching | Gap 8 | Gap 16 | Gap 32 | Sentence openings |
|---|---:|---:|---:|---:|---:|
| Original Split | 56.63% | 6.38% | 6.18% | 5.96% | 8.77% |
| Stage | 12.71% | 12.46% | 13.31% | 18.86% | 19.65% |
| Link | 15.10% | 16.49% | 17.64% | 20.21% | 22.97% |
| Link with positions alone | 11.93% | 11.57% | 12.24% | 17.52% | 19.00% |
| Link with pair terms alone | 12.72% | 15.56% | 16.42% | 16.75% | 21.24% |
| Link with another story's keys | 8.78% | 7.80% | 9.05% | 12.50% | 13.18% |
| Random targets | 4.15% | 4.36% | 3.86% | 3.41% | 3.54% |

On the primary gap of 16, Link recovered 37.83% of directed
links and 65.09% of pairwise precedence decisions. The first
piece was correct 50.37% of the time and the last 39.12%.
Whole-order gains in points and paired 95% intervals from 5,000
resamples of stories were 4.33 [3.54, 5.10] over Stage, 11.46
[10.52, 12.41] over Split, 13.78 [12.84, 14.73] over Random
and 8.59 [7.69, 9.52] over moving the keys to another story.
These passed the 12% whole-order and 32% link requirements
and cleared the two required two-point differences.

## Limits and reproduction

Pair terms can encode the stage implicitly too. Supervised
ordering, different training text, and small architecture changes
could explain the gain over the original forecasts. The comparison
does not show that sequence training is necessary for tree
representations, establish event comprehension or demonstrate
efficient inference for larger permutations. This is one seed on
reused open stories. Check whether a reader can switch between
local and interrupted predictions without an explicit gap marker.

Use source `24e84668` on a 3090 and the F359 archive plus dependencies.
With fresh OUT run `make test preflight`, check the control report,
then after admission use `make run verify`. The 4,096 updates took
3.3 seconds for Stage, 3.6 for Link and 3.1 for Random, excluding
the shared tree encoding, data checks, warmup and evaluation.
Reopening checkpoints recovered all outputs. The CPU check
independently recomputed the 24 scores from projected vectors,
choices, intervals, training logs and decision. Both full dev
suites passed. Artifacts are at
`~/data/research/llm-fundamentals/exp_00379/`.
