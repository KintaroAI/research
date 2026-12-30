# F421 · When should the reader use neighbors in time?

**Dual missed. Reopening predecessors passed the replication.**
[Plan](../tasks/00409-subword-timeread.md) · [Gates](../tasks/00409-subword-timeread.json)
· [Search and read](../dev/subword_timeread.py)
· [Scoring](../dev/timeread_probe.py) · [Tests](../dev/test_subword_timeread.py)
· [CPU audit](../dev/audit421.py) · Source `e01e2a11` · `exp/00421`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00421/001_timeread/verified.json)

**Search by similarity, then read the two preceding records.**
With a fixed search and reading budget this recovered the right
older name in both versions of 71 out of 384 stories. Replacing
the predecessors with unrelated text gave five wins. Splitting
the search between similarity and time gave 74 wins. The gain of
three missed the target of at least twelve.

## Give time some structure

[F416](../00416-subword-twotrees/README.md)'s rolling study stored
one record per queried story. Here each story has three consecutive
64-subword records in a bank of 24,576. The physical addresses are
permuted independently of arrival time. Reuse the two open panels
from [F407](../00407-subword-fallback/README.md) and
[F413](../00413-subword-freshnames/README.md).

Change one earlier spelling. A win requires the frozen reader to
prefer each version's correct next name in both versions. In each
panel, use the original coin to choose the stored spelling. Keep
the selected records and acceptance fixed across both versions.
Only the edited word can change the visible input. This measures
whether selected evidence changes prediction in the right direction.
It leaves rerouting on changed names untested.

* **Grouped** organizes records by similarity. **Time** organizes
  them by arrival. Both search at width 64. **Dual** divides
  F416's fixed budget between both trees. **Shuffle** replaces
  the second tree with the existing random storage order. Rank
  ties by physical address. Score repeated visits and keep two
  distinct finalists.
* Price both records on their ability to predict the last 96
  visible subwords, then choose the better one. The paths see
  neither true location nor the names being tested.
* **Walk** reads the chosen record and its two immediate
  predecessors. **Filler** replaces just those predecessors with
  unrelated records. Append the 96 observed subwords to each.
  Mix this prediction with a separate 160-subword recent view,
  assigning the retrieved view 75% on acceptance and 6.25% on
  decline. Both views always contribute.
* Among 576 paired stories, 192 have 96–159 intervening subwords.
  These nearby names are visible in the recent view. The 384
  older names lie at distances of 160–223 or 224–287. Only
  retrieved text can reveal their spelling.

## Where the older evidence came from

All counts below have denominator 384. Visited and Priced count
the actual record containing the edited name. Anchor counts how
often that same record won the price comparison. Same story counts
a winner from any of its three records. Reached includes finding
the edit by looking behind the winner.

| Index | Visited | Priced | Anchor | Same story | Reached by Walk | Walk wins | Filler wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| Grouped | 56 | 14 | 8 | 138 | 135 | 71 | 5 |
| Time | 92 | 19 | 11 | 96 | 95 | 50 | 6 |
| Dual | 87 | 17 | 10 | 132 | 129 | 74 | 5 |
| Shuffle | 50 | 15 | 10 | 126 | 123 | 71 | 6 |

Time visited more exact older cues than Grouped, yet it chose
a record from the right story 42 fewer times. **Grouping was
effective at finding a useful starting point.** Of Grouped's
71 wins, the edit was in the selected passage in five, the
immediate predecessor in 46 and the second predecessor in 20.
This count uses selected time minus the edited passage's time
for each older win in the two archived result arrays.

| Index with Walk | F407 older / 256 | F413 older / 128 | Nearby wins / 192 | Recent wins retained / 175 | Total / 576 |
|---|---:|---:|---:|---:|---:|
| Grouped | 48 | 23 | 174 | 173 | 245 |
| Time | 34 | 16 | 172 | 172 | 222 |
| Dual | 50 | 24 | 174 | 173 | 248 |
| Shuffle | 49 | 22 | 174 | 173 | 245 |

### Paired decisions

Effects are percentage points over 384 older pairs. Intervals
resample whole pairs 5,000 times within each panel and distance
band with seed 4211 and fixed banks. Added and Lost compare the
two methods on the same stories.

| Contrast | Added | Lost | Difference | 95% interval |
|---|---:|---:|---:|---:|
| Dual Walk − Grouped Walk | 11 | 8 | +0.78 | −1.30 to +2.86 |
| Dual Walk − Shuffle Walk | 8 | 5 | +0.78 | −1.04 to +2.60 |
| Grouped Walk − Grouped Filler | 66 | 0 | +17.19 | +13.54 to +20.83 |
| Grouped Walk − Time Walk | 43 | 22 | +5.47 | +1.56 to +9.38 |
| Dual Walk − Dual Filler | 69 | 0 | +17.97 | +14.32 to +21.88 |

Dual needed three points over Grouped and a positive lead over
Shuffle, both with positive lower bounds. The point estimate
missed the first requirement and both intervals include zero.
Grouped Walk exceeded the five-point replication threshold over
Grouped Filler with a positive lower bound. Both passed the 95%
retention guard. The final two comparisons are descriptive.

## Cost and limitations

Each layout spends 1,022 internal and 192 record scores, 920
reader positions for two prices and their references, 288 for
the retrieved view and 160 for the recent one. That is 1,368
logical positions per decision. Dual repeated 1,636 record visits
in 576 searches and Shuffle 1,481. No read required padding.

Batched seconds on CPU and an RTX 4090 for both banks combined.
Build includes key encoding and construction. Search includes
query encoding. Price includes the reference and selection.
Final reads include both spellings for Walk and Recent. Retrieval
and pricing run just once per pair. Charge shared operations to
each arm. Exclude source verification, controls and disk I/O.

| Index | Build | Search | Price | Final reads | Total |
|---|---:|---:|---:|---:|---:|
| Grouped | 5.936 | .241 | .827 | .333 | 7.338 |
| Time | .380 | .241 | .677 | .333 | 1.631 |
| Dual | 6.027 | .242 | .677 | .333 | 7.279 |
| Shuffle | 6.017 | .241 | .676 | .334 | 7.267 |

These are single measurements. Grouped ran first. Startup costs
can affect its price timing. The large build difference also
appeared in F416. Per bank, text, keys, placements, summaries,
a 32-bit physical-to-time map and two reserved padding records
cost 13,827,840 bytes with one tree and 18,119,936 with two.
Shared weights and temporary workspaces are excluded.

The neighbor result replicates previous evidence on the **same
two panels**. There are eight recurring name pairs. The recent
view overlaps the latest stored record by 64 subwords, but search
sees only the non-overlapping 96. Full 288-subword text won 447
pairs, and a supplied cue address won 493. The task leaves a large
gap between finding and using the right evidence. It does not
measure average text quality or generalization to new domains.

A useful next comparison would preserve the chronological walk
while changing how the first passage is retrieved. Check whether
a less expensive similarity index still finds the correct story.
Count the final strict wins and the placement cost.

## Reproduce

Use [the Makefile](Makefile) on GPU 1 with open F400, F407, F413,
F416 and their verified dependencies in `DATA`. Set `OUT` to a fresh
directory. Run `make test preflight` then `make run verify` after
checking the registered gates. The reader and search model remain
frozen. No closed exam access.

Nine tests passed. The supplied final records recovered every
original context. Substituting unrelated predecessors made both
older versions identical. Both panels reproduced Recent, Full,
supplied-address and Grouped Walk predictions. A fresh process
replayed every saved array. The separate CPU audit checked the
stored keys, traversal, physical and temporal addresses, pricing,
probability mixtures, costs, paired intervals and both decisions.
