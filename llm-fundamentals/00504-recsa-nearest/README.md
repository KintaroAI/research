# F504 · Wider search passed the frozen replacement tests

**The two recent reservation hypotheses failed. Both width-16 readers passed replacement.**
[Plan](../tasks/00492-recsa-nearest.md) · [Checks](../tasks/00492-recsa-nearest.json)
· [Rules](../dev/recsa_reserve.py) · [Runner](../dev/recsa_nearest.py)
· [Fixtures](../dev/test_recsa_nearest.py) · [CPU audit](../dev/audit504.py)
· Source `2371f156` · Tag `exp/00504`
· [Data](/home/user/data/research/llm-fundamentals/exp_00504/001_nearest/verified.json)

**Search16 preserved 73 of the same 78 correct stories and
added eight others.** The ordinary cost rose by .01115 [.00804,
.01445] bits per wordpiece and the first-choice error rate by
.00061 [−.00058, .00186] against Dense. Both upper bounds passed
the limits of .02 and .005. The extra computation matters.

## What changed

Keep the [F499](../00499-recsa-swap/README.md) frozen DenseLong
weights, 4K positions, means of rotated keys and log multiplicity
in the final mixture. At each level choose the current group and
fill remaining places by score. Near4 forces the latest four groups
including the current one. Early4 requires the current and earliest
three. Recent8 opens only the latest eight. WideNear8 reserves
eight **of sixteen**. The same candidates are scored at equal
widths, even with forced priorities. The implementation orders
positions chronologically within each level and concatenates levels
before softmax. The plan's chronological wording could suggest a
global ordering. No selected group changes position or weight.

| Policy | Bits | Ordinary correct | Strict /128 | Same /78 | First /256 | Both open /128 |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 2.05126 | 42,222 | 78 | 78 | 101 | — |
| Search8 | 2.09559 | 41,861 | 78 | 65 | 98 | 105 |
| Near4 | 2.10906 | 41,757 | 78 | 67 | 106 | 100 |
| Early4 | 2.16405 | 41,276 | 67 | 57 | 104 | 91 |
| Recent8 | 2.21789 | 40,982 | 5 | 5 | 18 | 2 |
| Search16 | 2.06240 | 42,182 | 81 | 73 | 112 | 122 |
| WideNear8 | 2.06323 | 42,178 | 83 | 75 | 112 | 122 |

Strict requires correct two-name preference on each edit. First
requires first place in the whole vocabulary on a single edit.
Both open requires at least one head in any layer to read the
exact earlier ID on each edit. Near4 **added** .01347 [.01082,
.01621] bits over Search8 despite saving .05499 over Early4.
It also missed the 71 required identities. WideNear8 added
.00082 [−.00021, .00187] against Search16. Neither saved the
specified .01. The same-width comparisons give no reason here
to force recent priority.

## What the wider reader costs

| Width | Mean valid scores per head | Mean exact values | Padded scores per query |
|---|---:|---:|---:|
| 8 | 149.56 | 60.06 | 192 |
| 16 | 264.63 | 122.63 | 320 |

A width-16 query can visit twice as many exact words. These
figures exclude projection and indexing costs. Eager PyTorch
elapsed time was not a decision criterion. The faster kernel
from earlier studies uses different scoring and width.

The 16 ordinary windows contain 65,536 next-word targets. The
128 stories contain unrelated text before both mentions. This
does not establish remote recall. [F502](../00502-subword-namecheck/README.md)
has a different Recent method with a much larger exact local band.
[F508](../00508-recsa-width/README.md) repeats this search on
other identities and measures a time-only control at width 16.

## Verification

Run `make test preflight run verify CACHE=/path/to/cache OUT=/fresh/directory`
with the listed archives. The control reproduced all F499 answers
and forecasts. Fixtures checked explicit priority, hidden edits
and full coverage. Fresh replay, CPU audit of every saved leaf,
5,000 paired bootstrap draws and both development suites passed.
