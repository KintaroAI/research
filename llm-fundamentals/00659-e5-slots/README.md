# F659 · Changing which source to drop did not improve hard retrieval

[Plan](../tasks/00647-e5-slots.md) · [Outputs](/home/user/data/research/llm-fundamentals/exp_00659/001_slots/) · [Campaign](../../MEMORY_SIX_HOURS.md)

**Negative result for the replacement rule.** With the same second
read, freeing a protected slot changed 31 hard returns in larger
pools. It completed **one** previously incomplete set and broke
**one** that worked. Both policies retrieved all designated sources
in 143/1,165 cases. The same one-for-one trade occurred on the
original pools. The four extra complete sets overall in larger
pools were confined to two-source questions.

The more promising signal concerns **which paragraph to read**.
Following the first new link beat reading the E5 runner-up by nine
hard cases using either replacement rule in the larger pools. The
comparable original-pool difference was uncertain. Keep the original
slot rule and look at how often a useful second title is available.

## Controlled comparison

Repeat [F645](../00645-e5-expand/README.md) on all 2,417 MuSiQue-Ans
dev questions. Separately pool the same histories into 302 disjoint
blocks, each with eight or nine histories. Preserve distinct addresses
for repeated occurrences within a history. Shuffle pooled addresses.
No gold IDs, pool origin, answer, or decomposed questions enter search.
Reusing open questions with more distractors gives a stress test.
Unannotated alternatives can be present in these larger pools.

Link reads the top E5 passage and uses mentioned titles. Follow reads
its highest-ranked new entrant if present, falling back to the E5
runner-up. Parallel always reads the runner-up. Both offer one
matching fresh title if at least two candidates exist. Free keeps the
anchor and replaces the lowest E5 result without first-pass title
credit, falling back to the lowest of the three. It may evict the
runner-up or the second source. Shift moves the nominee halfway around
the pool. Rank takes its highest E5 result. Rotate keeps the nominee
and changes the victim cyclically among the three positions.

| Complete sets | Original all | Original hard | Pooled all | Pooled two | Pooled three | Pooled four | Pooled hard | Hard any |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eligible | 2,417 | 1,165 | 2,417 | 1,252 | 760 | 405 | 1,165 | 1,165 |
| Link | 835 | 143 | 784 | 672 | 106 | 6 | 112 | 1,075 |
| Follow | 877 | 172 | 824 | 681 | 134 | 9 | 143 | 1,075 |
| Parallel | 873 | 166 | 817 | 683 | 128 | 6 | 134 | 1,077 |
| FreeFollow | 880 | 172 | 828 | 685 | 134 | 9 | 143 | 1,076 |
| FreeParallel | 876 | 168 | 818 | 684 | 128 | 6 | 134 | 1,078 |
| FreeFollowShift | 829 | 137 | 769 | 665 | 99 | 5 | 104 | 1,069 |
| FreeFollowRank | 836 | 144 | 783 | 672 | 106 | 5 | 111 | 1,077 |
| FreeFollowRotate | 837 | 145 | 762 | 651 | 106 | 5 | 111 | 1,072 |

## Pooled hard cases

For FreeFollow against each comparator the last columns are 95% paired
intervals in percentage points over 20,000 draws with seed 659. Group
by normalized questions and directed nomination pairs in either read,
or by archive blocks. There were 1,054 eligible connected components
and 300 eligible blocks. The largest component held 13 questions.
All five required contrasts had at least 25 changing components and
31 changing blocks. The predeclared test failed against Follow.

| Comparator | Changed returns | Gained | Lost | Components | Blocks |
|---|---:|---:|---:|---:|---:|
| Follow | 31 | 1 | 1 | −0.26 to +0.26 | −0.26 to +0.25 |
| Parallel | 99 | 10 | 1 | +0.09 to +1.60 | +0.26 to +1.35 |
| FreeFollowShift | 227 | 39 | 0 | +1.83 to +5.18 | +2.39 to +4.39 |
| FreeFollowRank | 198 | 32 | 0 | +1.39 to +4.46 | +1.87 to +3.70 |
| FreeFollowRotate | 227 | 39 | 7 | +0.92 to +4.75 | +1.68 to +3.86 |
| Link | 227 | 39 | 8 | +0.79 to +4.67 | +1.62 to +3.75 |
| FreeParallel | 91 | 10 | 1 | +0.09 to +1.61 | +0.18 to +1.41 |

The pooled read-by-slot interaction was zero, with both intervals
between −0.26 and +0.26. Against FreeParallel the original histories
gave eight gains and four losses, with component interval −0.35 to
+1.18. No single repeated directed nomination removed the positive
pooled net in the table. Individual source links can still be highly
correlated. Of 161 distinct directed nominations on the hard pooled
subset, 34 recurred.

## Why did the extra freedom accomplish so little?

Link missed 1,053 hard pooled cases. Only 344 could be completed by a
single allowed replacement while keeping the anchor. Using the chosen
slot, the number repairable by some nominee went from 265 to 283.
Requiring a matching title in the second read cut both to **39**.
Both realized all 39 and broke eight Link successes. Free made 227
changes including ten from previously saturated results. It removed
12 runner-ups and three second read sources. It added 88 required
addresses and displaced 43, completing 87 and breaking 33 directed
dependencies relative to Link. No selection among the matching titles
can close most of this gap.

## Costs and checks

For each query the two slot rules share the exact bodies. In the
pooled run each policy scored 381,284 windows across questions and
tested 347,183 eligible titles against each of the question, anchor
and second source. There were 2,417 reads of each kind. The anchor
bodies used 1,129,156 bytes, Follow second reads 1,317,443 bytes
and Parallel 1,207,420. FreeFollow returned 5,153,545 bytes. The
original run used 48,320 comparisons and 42,084 checks at each stage.
Pooled archives contained 47,633 records and 146,343,936 bytes of
vectors versus 48,315 and 148,439,040 before pooling. The map, phase
timings and byte counts are in pools.json and the two work files.

The gate reproduced F645 and verified duplicate and missing titles,
deleting required evidence, saturation, reversal and address remapping.
The independent audit replayed 2,417 rankings, source selections and
3,987 labeled dependencies in each condition, plus the paired scores.
No reader ran. Use the F612, F626 and F645 assets from the
[Makefile](Makefile) and a fresh output path.

```sh
make setup check OUT=/tmp/slots-new
make rank score audit OUT=/tmp/slots-new
```
