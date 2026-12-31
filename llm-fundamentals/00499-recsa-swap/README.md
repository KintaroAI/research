# F499 · Keep the original positions when swapping in a tree

**Improved by count. Missed on the same stories. No direct replacement passed.**

[Plan](../tasks/00487-recsa-swap.md) · [Checks](../tasks/00487-recsa-swap.json)
· [Operator](../dev/recsa_variant.py) · [Runner](../dev/recsa_swap.py)
· [Tests](../dev/test_recsa_swap.py) · [CPU audit](../dev/audit499.py)
· Source `85e1fa50` · Tag `exp/00499`
· [Data](/home/user/data/research/llm-fundamentals/exp_00499/001_swap/verified.json)

**Using original rotary coordinates before pooling and counting
the size of each group saved 1.06987 [1.04446, 1.09349] bits per
subword against the rank-based tree.** That gave the same number
of successful name pairs as Dense. The identities changed. Each
method won 13 stories the other missed. The remaining cost was
.04433 extra bits per subword against a limit of .02.

## Only the attention changes

[F496](../00496-subword-replay/README.md) used a different binary
tree. Here we use the chronological groups of eight from
[F415](../00415-recsa-pool/README.md). All comparisons except
Adapted use the same frozen DenseLong, FP32, 16 open report rows
and 65,536 next subwords. Strict pairs require preferring the
right name on both of two edits. Same counts the intersection
with Dense. First counts individual answers in first place across
the full vocabulary. Changed counts different ordinary top choices.

| Attention | Bits per ID | Correct /65,536 | Changed | Pairs /128 | Same /78 | First /256 |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 2.05126 | 42,222 | 0 | 78 | 78 | 101 |
| Rank | 3.16546 | 33,735 | 22,033 | 41 | 33 | 35 |
| Pooled | 2.98410 | 35,027 | 19,855 | 37 | 28 | 24 |
| RankCount | 5.60525 | 18,424 | 43,469 | 0 | 0 | 0 |
| Absolute | 2.12932 | 41,646 | 7,601 | 68 | 59 | 113 |
| AbsoluteCount | 2.09559 | 41,861 | 5,405 | 78 | 65 | 98 |
| Adapted | 2.11582 | 41,654 | 7,799 | 69 | 57 | 107 |

Rank resets positions within each selected list. Pooled uses
the F415 key poolers in place of simple means. Adapted changes
the weights too, using LearnedLong. Absolute rotates queries
and keys at the original positions, then averages the rotated
keys. Each Count version adds the natural log of the number of
represented words to each remaining group's score. This gives
the correct mass for equal scores. For heterogeneous groups it
loses both within-group softmax weighting and variation in scores.

Absolute alone saved 1.03614 [1.01029, 1.06045] bits over Rank.
Counting saved another .03373 under Absolute. Under Rank the
same change **added** 2.43979 [2.39947, 2.48056] bits. Positions
and multiplicity interact. A rule that gives distant groups more
weight can amplify errors in their scores.

## What passed and what failed

The original plan says to keep 90% of Rank's wins. The scorer
implemented that as a count comparison, consistent with previous
count tests. It returns success for the primary gain and count
test. A stricter reading requires solving the same examples.
AbsoluteCount kept **36 of 41**, one short of the 37 needed.
Against Full it kept **65 of 78** and missed both ordinary
guards. First-choice error increased by .00551 [.00377, .00717],
over .005 allowed. No arm passed as a replacement under either
retention definition. [F504](../00504-recsa-nearest/README.md)
requires the intersection explicitly.

All 128 F431 Lead pairs include 3,072 extra IDs **before** both
mentions. All the questions fit within four local layers. This is
a nearby skill in a longer input. No interrupted test here. The
16 windows and 128 paired questions are reused open data. The
intervals resample whole windows or stories 5,000 times.

## Cost and checks

At the last query each head scored 192 candidates, combining 64
exact values and 112 remaining summaries. Averaged over positions
it scored 149.56 and combined 60.06 exact values with 73.99
summaries. These are work counts. No latency comparison was run.
The implementation reuses the F415 PyTorch path.

Use `make test preflight run verify CACHE=/path/to/cache OUT=/fresh/directory`
with the F146 cache and listed archives. Tests recovered both
original operators, checked coverage, full opening, repeated keys,
future isolation, dense costs, choices and prompt placements.
Fresh-process replay reproduced every forecast and the CPU audit
verified identities, work, prices, intervals and decisions. Both
development suites passed.
