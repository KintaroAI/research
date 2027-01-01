# F614 · One summary layer over pairs of E5 windows

[Interactive results](/home/user/data/research/llm-fundamentals/exp_00614/001_pairs/index.html) · [Plan](../tasks/00602-e5-pairs.md) · [Flat search](../00612-e5-retrieval/README.md) · [Deep tree](../00613-e5-tree/README.md) · [Saved evidence](/home/user/data/research/llm-fundamentals/exp_00614/001_pairs/)

**Scanning one layer of pair summaries preserved 354 of the 392 complete
LongMemEval retrievals in time order and 365 in similarity order.**
The deep trees preserved 332 and 345. Both direct methods passed the
90% quality threshold using 56.1% of flat vector comparisons. This
establishes a baseline for training a better summary or adding another
level. It gives no universal quality ceiling.

**Verified 1 January 2027.** Source `exp/00614` with retrieval code
at `7f5e364c`. Frozen CPU retrieval on the open F611 suite, seed 610.
No training, public answer generation or closed exam.

## An index with two levels

* The lower level contains the exact F612 vectors for the original
  windows. One short observation produces one vector. A long observation
  yields 480-WordPiece windows with 32 overlap. All windows keep their
  original record address.
* The upper level contains one vector for AB, one for CD and so on.
  For each disjoint pair compute the unit-normalized sum of the two
  768-dimensional E5 vectors. An odd last window stays unchanged.
  Time uses the input order. Group uses the F444 similarity permutation
  before pairing. Its partitioner only computes the permutation.
  There are no higher summaries in the search index.
* Each question scores every summary by cosine similarity and opens
  the best eight. A tie favors the earliest original window. Score at
  most 16 original windows, keep the strongest per record and return up
  to four distinct full records. The system sees only the current text
  and the visible prefix. Gold support is used for evaluation.
* Pairing changes coverage as well as depth. We separately kept the
  original F613 bottom groups exactly and bypassed all higher routing.
  The [depth check](siblings.py) verifies both original rankings and
  costs before evaluating the change.

## LongMemEval S

The quality target required retaining at least 353 of the same 392 flat
wins. All requires the entire labeled set among four records, Any requires
one. A new success cannot replace a lost one in the retention calculation.
The 470 eligible questions include 14 that require more than four sources.
All 30 questions without evidence received results. Charge work on all 500.

| Search | Any | All | Kept | New | Lost | Comparisons | Cached p50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Flat | 455 | 392 | 392 | 0 | 0 | 133,692 | .233 |
| Deep time | 433 | 337 | 332 | 5 | 60 | 51,363 | .286 |
| Time pairs | 443 | 365 | 354 | 11 | 38 | 74,957 | .212 |
| Deep similarity | 432 | 354 | 345 | 9 | 47 | 51,817 | .301 |
| Similarity pairs | 442 | 374 | 365 | 9 | 27 | 74,961 | .184 |

**Time pairs** retained 90.3%. Among flat wins they recovered 39
missed by the deep time tree and dropped 17 previously retained.
**Similarity pairs** retained 93.1%, recovering 30 and dropping 10
relative to the deep similarity tree. Across all eligible questions,
the paired changes were +49/−21 and +34/−14, respectively.

| Required records | Flat wins | Time pairs retained | Similarity pairs retained |
|---|---:|---:|---:|
| One | 156 | 149 | 150 |
| Two | 201 | 184 | 188 |
| Three | 28 | 19 | 23 |
| Four | 7 | 2 | 4 |

The two methods retained 205 and 215 of the 236 multi-source wins.
The small four-source denominator makes that row uncertain. Among all
127 temporal questions the scan got 94 complete, time pairs got 84 and
similarity pairs got 91. Among 121 multi-session questions the counts
were 89, 78 and 79. Among 72 updates they were 69, 64 and 67.

### What limits quality?

The differences start inside the chosen pairs. Out of 66,731 complete
pairs across the 500 histories, both windows belonged to the same
session in 55,028 time pairs (82.5%) and 18,535 similarity pairs
(27.8%). Each order also had 230 singleton tails. Sequencing and the
mix of sessions within a summary change together.

* Time lost a required address before ranking on 31 of 38 losses.
  Similarity did so on 12 of 27. Every lost case returned four slots.
  In the remaining cases some window from every required record reached
  the ranker, but it could be a weaker window than the one that won the
  full scan.
* The [coverage trace](diagnostics.py) records the first summary rank at
  which all needed addresses appeared on each flat success. The slider
  on the [page](/home/user/data/research/llm-fundamentals/exp_00614/001_pairs/index.html)
  reads this fixed ordering. No extra ranking policy was tested.

| First summaries inspected | Time coverage of 392 | Similarity coverage of 392 |
|---:|---:|---:|
| 4 | 305 | 335 |
| **8, tested** | **361** | **380** |
| 10 | 377 | 386 |
| 16 | 389 | 390 |
| 32 | 391 | 392 |

At eight, even perfect final selection could retain at most 361 and
380. Similarity actually kept 365. Improving the choice of windows
within each selected session may matter alongside better summaries.

### Holding the old bottom groups fixed

F613's balanced splits produced 120,772 singleton parents and just
6,460 true pairs. Directly scoring those 127,232 parents tests the
effect of skipping the higher levels at the original grouping. It
also explains why this control comes so close to exhaustive search.

| Old groups scored directly | Kept of 392 | Recovered / dropped vs deep on flat wins | All of 470 | Work vs flat |
|---|---:|---:|---:|---:|
| Time | 378 | 51 / 5 | 378 | 98.7% |
| Similarity | 365 | 32 / 12 | 366 | 99.1% |

Bypassing upper routing helped in both orders, even holding the old
groups fixed. It does not isolate the quality of the summary vectors
from the search budget. Almost 95% of those parents are unchanged
leaves. The literal similarity pairs retained the same count as the
old bottom control but exchanged 13 wins in each direction.

## Remaining panels

| Evidence in the first four | Eligible | Flat any / all | Time pairs any / all | Similarity pairs any / all |
|---|---:|---:|---:|---:|
| MuSiQue-Ans dev | 2,417 | 2,273 / 633 | 2,275 / 635 | 2,276 / 633 |
| LoCoMo-Plus Cognitive | 401 | 26 / 1 | 34 / 1 | 34 / 1 |
| NoLiMa isolated 16 | 58 | 16 / 16 | 16 / 16 | 16 / 16 |
| NoLiMa isolated 256 | 58 | 5 / 5 | 9 / 9 | 7 / 7 |
| NoLiMa host lines 16 | 58 | 42 / 42 | 42 / 42 | 42 / 42 |
| NoLiMa host lines 256 | 58 | 18 / 18 | 15 / 15 | 20 / 20 |

On MuSiQue time pairs added six and lost four. Similarity pairs added
three and lost three. All methods still recovered just 5/405 four-hop
chains. At least one window from every required paragraph reached
ranking on 2,019 time and 2,035 similarity questions. A better order
among retrieved paragraphs could matter much more here. On LoCoMo-Plus
both kept the lone complete flat pair.

On isolated NoLiMa, rotating the question across unrelated templates
gave 1/58 hits at size 16 and zero at 256 for both. The intact short
score still tied F611's uniform random sample. At 256 time kept all
five flat hits and added four. Similarity added three and lost one.
Short histories were fixed prefixes. The original host wording
changes with length and remains a separate diagnostic.

| Generated task | Eligible per size | Flat | Time pairs | Similarity pairs |
|---|---:|---:|---:|---:|
| MQAR supported exact copy | 8 | 7 / 7 / 6 | 7 / 7 / 6 | 7 / 7 / 7 |
| Bridges | 2 | 2 / 2 / 2 | 2 / 2 / 2 | 2 / 2 / 2 |
| Revisions | 4 | 4 / 4 / 4 | 4 / 4 / 3 | 4 / 4 / 4 |
| Chains | 3 | 1 / 1 / 1 | 1 / 1 / 1 | 1 / 1 / 1 |
| Constraints | 2 | 2 / 2 / 1 | 2 / 2 / 1 | 2 / 2 / 1 |

Columns show complete retrieval at 16, 256 and 4,096 records. Some
queries arrive at earlier cutoffs. The same scripted reader copied
20/24 and 21/24 MQAR values with evidence versus 24/24 for the word
index. This small generated test is the only answer check. At 4,096
both pair orders recovered both bridge cues. Deep time had missed
both and deep similarity had missed one.

## Costs and limitations

For n visible windows the search scores ceil(n/2) summaries plus up
to 16 windows. Linear-time partitioning selects the best eight at
fixed dimension. A growing stream with a query after each window
therefore still incurs quadratic total query work. At 4,096 windows
this takes 2,064 comparisons versus 158 for F613. On the small MuSiQue
archives both pair methods needed 62,838 comparisons versus 48,320
flat. On LoCoMo-Plus time and similarity used 124,824 and 124,821
versus 236,501 flat. The old half-scan target was suspended for this
quality test. Both pair methods exceeded it on LongMemEval.

Each snapshot rebuilds. Time pairing is linear. Group preserves the
F444 partition ordering, adding a pass over the vectors per binary
depth during construction. LongMemEval cached writes totaled 600 ms
for time and 4,308 ms for similarity versus 404 ms flat. Mean bytes
returned per query were 46,343, 47,532 and 47,640. The first two
returned fewer than four addresses on six and zero questions. Live
array storage is 3,088 bytes per window plus 6,152 per summary
on this 64-bit machine. That is about 24.08 MiB for 4,096 single-window
records. Excludes text, shared memoization, temporary arrays and Python
overhead. Search medians include cached lookup and ranking. Adjacent
runs are not a controlled speed test. The same fresh encoding step
took a median 5.98 ms in F612. No end-to-end speedup is established.

## Checks and reproduction

[Makefile](Makefile) · [Pair index](../dev/e5_memory/pairs.py) · [Time](../dev/e5_memory/pair_time.py) · [Similarity](../dev/e5_memory/pair_group.py) · [Ordering](../dev/recsa_partition.py) · [Tests](../dev/e5_memory/test_pairs.py) · [Independent replay](../dev/e5_memory/verify_pairs.py) · [Comparisons](../dev/e5_memory/pair_audit.py) · [Page](page.py)

Use the [suite guide](../../MEMORY_EVAL.md), F612 cache, F612 and
F613 logs, and the topic venv with NumPy 2.4.2. Run on CPU from the
repository root with fresh destinations.

```bash
base="$HOME/data/research/llm-fundamentals"
work="$(mktemp -d)"
cp -r "$base/exp_00612/vectors" "$work/vectors"
TMPDIR=/dev/shm make -C llm-fundamentals/00614-e5-pairs all \
  CACHE="$work/vectors" OUT="$base/exp_00614/reproduction"
```

The original ran check, score and verify, both diagnostic scripts
and the page. The setup checked the six source files, all four input
digests and the original cache. Full opening matched flat rankings
on first cases from each family and size. Tests covered cutoffs,
irregular sizes, singleton tails, equal scores, repeated addresses and
a planted hit destroyed by moving its summary. The Group order matched
the original algorithm without constructing upper summaries. Independent
replay matched all 7,274 query rows including eligibility, rankings,
work and scores. A second reviewer verified paired changes, template
rotation and the bottom-group counts. These checks share the original
vectors and F444 ordering. See each panel's paired logs and
`visited.jsonl`, plus `summary.json`, `siblings.json` and
`diagnostics.json` for the traces. No held-out generalization claim.

## Next proposal

Keep the exact pair groups. Add one layer grouping two neighboring
pairs and open the best 16 of these larger groups before selecting
eight pairs as here. Measure which of the 365 similarity and 354 time
wins survive each decision. Compare normalized pooling to a learned
combiner later with the same pair messages and search budget. This
would locate the cost of a single added routing step.
