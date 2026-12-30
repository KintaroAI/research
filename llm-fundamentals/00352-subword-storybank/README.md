# F352 · Can a reader find one older story among thousands?

**Passed at 6,144 records** · [Plan](../tasks/00340-subword-storybank.md)
· [Index](../dev/storybank_index.py)
· [Paired trials](../dev/storybank_probe.py)
· [Study](../dev/subword_storybank.py)
· [Tests](../dev/test_subword_storybank.py)
· [CPU recount](../dev/audit352.py)
· Source `8a98ebe3` · `exp/00352`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00352/001_storybank/verified.json)

**The tree saved 0.01038 bits per new subword when its memory
contained the story.** The crucial decision was whether to use
a selected passage. Always opening the best finalist cost 0.02405
extra bits on these same queries. With the source missing, turning
down uncertain passages limited the extra cost to 0.00019 bits.

## Give the same query two memories

[F348](../00348-subword-gap/README.md) priced all four candidate
passages to find the source of a resumed story. Here we have up to
6,144 records, each 64 subwords long. Keep the 32 omitted subwords,
96 observed subwords and 32 new targets from F348. All test stories
come from those previously scored open examples. No training.

Take 4,096 active stories in two groups. Store a group's 2,048
earlier records with 4,096 shared distractors. Every query runs
on both banks. In one, the correct older record is available.
In the other, it is missing. This changes a third of the bank.
The two available record sets have identical size. Neither search
nor pricing receives a presence flag, document identifier, trial
number or another decision. Bank positions and queries are shuffled.

At 384 records, divide each group in eight and add 128 shared
distractors to each pair of 256-story subsets. The same 4,096
queries recur, each with and without its source. Since one question
is tested both ways, a system that always reads must sometimes
insert a different story.

## Choose four finalists

Use the frozen [F325](../00325-subword-suffix/README.md) keys as in
F348. Each record has 384 signs in 48 bytes. Queries average six
16-ID projections before taking signs. The [F339](../00339-subword-indexscale/README.md)
tree previously searched a different kind of 48-byte key. Here
unit vectors from signs determine the grouping.

* **Grouped** divides records by balanced binary partition down to
  groups of three. Each non-root group stores its normalized sum
  in FP16. Compare both children of each surviving group with the
  query and keep up to 16. The query's common normalization factor
  can be dropped from all the comparisons. Score the final 48
  records by Hamming agreement, unpacking only selected addresses.
* **Order** keeps consecutive records in the same tree shape under
  the same search budget.
* **Sign**, **Float** and **Trigram** independently score every
  record by Hamming agreement, cosine of continuous keys or
  Jaccard overlap of case-folded character triples. Full scans
  supply no information to the selective searches.

## Open or refuse

Compare three decisions on each list. First opens the highest-ranked
record directly. Price uses frozen F258 to score the 96 **observed**
IDs under each of the four finalists and chooses the cheapest one.
Guard takes Price's choice only if that record reduces the total
surprise of the final 64 observed IDs, against the observed prefix
alone, by more than log₂(bank size) bits. That threshold is 8.58
bits at 384 records and 12.58 bits at 6,144. It charges the length
of an address. Guard reuses 64 of the same IDs that Price used to select
the record. It is a heuristic without a calibration guarantee.

Bind choices before measuring later predictions. If accepted, append
the observed query directly after the selected passage. If refused,
use Suffix, the 96 observed IDs alone. Keep the decision through
32 predictions, giving the reader earlier true targets. Located
is the supplied correct address for reference when available.

## Can this reader benefit?

On separate F348 pilot stories, form two 384-record banks with
128 active stories each and 256 shared distractors. Located cost
2.28531 bits per new ID versus 2.37061 for Suffix. Savings of
0.08530 across all 256 pilot continuations cleared the 0.02
[requirement](../tasks/00340-subword-storybank.json). Grouped
Guard opened 84 of 512 trials. Nothing was fitted on this pilot.

The setup reproduced 256 previously published F348 feature rows
and readouts. At exhaustive width the tree matched the full scan
for 16 stored self-queries. Rotating them moved every answer.
Changing unrelated query rows preserved individual rankings.
Independent column reads matched the four candidate scores.
Directly evaluating openings and refusals recovered the cached
decision costs. All pilot and report assignment checks passed.

## Available sources

At 6,144 records the grouped tree checked 302 vectors. The correct
source reached the four finalists in **1,135 of 4,096 queries**.
Price selected the right one in 1,049 cases. Guard opened just
496 passages, 442 of them correct. That is 89.11% correct among
openings and 10.79% of all available sources. The conservative
threshold also turned down 607 correct Price selections.

Each row below uses 4,096 queries. **Top four** counts the questions
with the right source among the finalists. **First**, **Price**
and **Guard** count correct addresses across all trials, including
refusals as misses. The final columns give the observed prediction
cost in bits per new subword, lower is better. On exactly these
queries Suffix cost **2.48146**, Located **2.39336**.

| Records | Search | Top four | First | Price | Guard | Openings | First bits | Price bits | Guard bits |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 6,144 | Grouped | 1,135 | 690 | 1,049 | 442 | 496 | 2.53630 | 2.50551 | 2.47108 |
| 6,144 | Order | 279 | 190 | 268 | 99 | 139 | 2.56157 | 2.53702 | 2.47915 |
| 6,144 | Sign | 1,332 | 762 | 1,222 | 515 | 557 | 2.53156 | 2.50038 | 2.47051 |
| 6,144 | Float | 1,522 | 894 | 1,397 | 614 | 661 | 2.52701 | 2.49489 | 2.46923 |
| 6,144 | Trigram | 1,276 | 745 | 1,183 | 588 | 637 | 2.52996 | 2.49952 | 2.47015 |
| 384 | Grouped | 2,538 | 1,729 | 2,432 | 1,395 | 1,441 | 2.50286 | 2.46221 | 2.45394 |
| 384 | Order | 2,006 | 1,457 | 1,906 | 1,098 | 1,157 | 2.51473 | 2.48161 | 2.45955 |
| 384 | Sign | 2,603 | 1,749 | 2,487 | 1,417 | 1,465 | 2.50186 | 2.45988 | 2.45359 |
| 384 | Float | 2,764 | 1,955 | 2,626 | 1,496 | 1,538 | 2.49274 | 2.45593 | 2.45225 |
| 384 | Trigram | 2,523 | 1,701 | 2,369 | 1,424 | 1,476 | 2.49728 | 2.45998 | 2.45113 |

When the source was available in the larger bank, directly opening
the Grouped first choice cost an extra 0.05483 bits over Suffix.
Always opening Price's winner still cost an extra 0.02405. Guard
saved 0.01038 bits, recovering 11.78% of Located's available gain.
All three full scans found the correct source among the four more
often and had slightly lower Guard losses. The grouped search
traded some accuracy for far fewer scores.

## Missing sources

Group membership is hidden. All openings count here, including a
different story that happens to help prediction. Price always
opens one. Guard opened **68 of 4,096** in the larger grouped
bank and fell back to Suffix on the other 98.34%.

| Records | Search | Guard openings | First bits | Price bits | Guard bits |
|---:|---|---:|---:|---:|---:|
| 6,144 | Grouped | 68 | 2.56337 | 2.54119 | 2.48166 |
| 6,144 | Order | 44 | 2.57195 | 2.54745 | 2.48147 |
| 6,144 | Sign | 70 | 2.56385 | 2.54158 | 2.48170 |
| 6,144 | Float | 78 | 2.56148 | 2.53961 | 2.48171 |
| 6,144 | Trigram | 76 | 2.55747 | 2.53702 | 2.48180 |
| 384 | Grouped | 107 | 2.57411 | 2.55159 | 2.48215 |
| 384 | Order | 93 | 2.57343 | 2.55221 | 2.48192 |
| 384 | Sign | 106 | 2.57395 | 2.55228 | 2.48201 |
| 384 | Float | 117 | 2.57544 | 2.55184 | 2.48207 |
| 384 | Trigram | 122 | 2.56441 | 2.54322 | 2.48167 |

In the larger grouped bank, always opening Price's winner cost
0.05973 extra bits when the source was missing. Guard cut that to
0.00019. With an equal mix of available and missing sources,
Grouped Guard saved 0.00509 bits per target across both conditions.
That average will depend on how often the correct source is stored.

## Evidence at the larger size

Use 5,000 paired bootstrap draws of 1,024 original active quartets.
Each draw keeps both banks for all four queries. Intervals hold
the banks and their composition fixed. The first three rows are
required together. Positive savings and positive excess costs
have opposite practical meanings.

| Comparison at 6,144 records | Estimate | Paired 95% interval |
|---|---:|---:|
| Grouped minus Order top-four coverage, points | +20.90 | +19.51 to +22.34 |
| Available, Grouped Guard bits saved vs Suffix | +0.01038 | +0.00870 to +0.01214 |
| Missing, Grouped Guard extra bits vs Suffix | +0.00019 | −0.00019 to +0.00056 |
| Available, Grouped Guard bits saved vs Order Guard | +0.00807 | +0.00627 to +0.00988 |
| Missing, Grouped Price extra bits vs Suffix | +0.05973 | +0.05651 to +0.06308 |

Coverage improved, savings cleared the required 0.005 bits and
the upper bound on excess cost was below 0.005 bits. That last
test permits some harm. At 384 records the extra 0.00069 bits
had a positive interval (0.00017 to 0.00124). There is no promise
that every refusal or every opening improves prediction.

## Search and storage costs

Count vector scores on one static bank. The tree has seven or
eleven binary levels ending in groups of three. With width 16,
after the initial levels each step considers 32 child summaries.
The number of comparisons per query grows logarithmically at
fixed width, while the static index and original text grow linearly.
Construction repeatedly sorts the members of each partition and
can cost O(N log² N) with fixed vector width and iteration count.
This bound assumes a new static layout. Updating a live tree
was outside the comparison. Summaries, keys and strings have
different scoring costs.

| Records | Parent scores | Leaf scores | Full scan | Sign bytes | Placement bytes | FP16 summary bytes | Tree total | Packed original text |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 384 | 126 | 48 | 384 | 18,432 | 1,536 | 195,072 | 215,040 | 43,008 |
| 6,144 | 254 | 48 | 6,144 | 294,912 | 24,576 | 3,144,192 | 3,463,680 | 688,128 |

Tree total excludes original text, shared models, projection,
working memory and audit files. Packed text assumes 14 bits per ID.
UInt16 text takes 49,152 or 786,432 bytes. Each FP16 summary takes
768 bytes and each leaf key 48. At 6,144 records the visited
vectors total 197,376 bytes before placement, versus 294,912 for
a packed Sign scan. At 384 records they total 99,072 bytes, over
five times the small packed scan. The harness also keeps raw keys
and full scans for independent comparisons.

Pricing four candidates costs twelve F258 passes. The inputs for
each are 95, 127 and 159 positions. Guard also uses two reference
passes of 63 and 95 positions, shared across lists and both support
conditions. When taken independently this totals 1,682 input
positions before the final prediction pass of 191 positions for
an opening or 127 for a refusal. A purely direct read skips those
fourteen passes. In the harness, Price and Guard share the earlier
record's predictions. A refusal uses the cached Suffix costs.

On the two larger banks together, 8,192 trials, Grouped took
1.64 s to build, 1.71 s to search and 11.49 s to price the four
finalists. The full Sign scan took 3.28 s, Float 5.05 s and
Trigram 11.33 s after 0.78 s of indexing. At the smaller size
the Sign scan was faster (0.17 s versus 0.83 s for Grouped search).
The key encoder took 3.76 s for all 8,192 records and 5.17 s for
the 4,096 queries, shared across all banks. The observed suffix
reference took 0.86 s. Reading all Price winners for the larger
Grouped comparison took 1.12 s.

The RTX 4090 was shared. The harness computes all alternatives
for audit, caches reusable results and times batched CPU and
GPU stages. It gives no overall speed guarantee. Evaluating the
finalists took much longer than locating them. A practical next
test would compare rare observed words for narrowing the list and
a cheaper rule for refusing an unsupported passage. The source
failed to reach the four finalists in 72.29% of the large Grouped
trials where it was available.

## Reproduce

Nine synthetic tests passed. GPU replay reproduced decisions and
costs. A separate CPU check recounted both panel assignments,
every path and finalist, support labels, refusals, read costs and
paired intervals. This study peaked at 954 MiB in sampled GPU
memory during main scoring. The closed exam stayed sealed.

Use a fresh output directory and the [Makefile](Makefile), with
`DATA` pointing to the archived studies including F348 and `CACHE`
pointing at the [F257 cache](../00257-subword-corpus/README.md).

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
```

Check the [gates](../tasks/00340-subword-storybank.json) against
`$OUT/setup.json` before scoring.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
