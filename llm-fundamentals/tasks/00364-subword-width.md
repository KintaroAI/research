# F376 · Does looking down more branches improve prediction?

[F370](../00370-subword-offset/README.md)'s Random learner
matched the correct older story in its top four on 648 of 1,536
questions with a full scan. Limiting its tree to width 16 reduced
that to 442, still above Rare's 387. Its guarded prediction
advantage over Rare was uncertain. Freeze that checkpoint and
test whether a wider search helps the reader on independent open
stories. No new fitting. Keep the closed exam sealed.

## Fresh stories and fixed questions

Take new cases from **only shard 47** of the pinned open
TinyStories source. F360 stopped after shard 46. Shard 48 stays
unused. Exclude canonical duplicates from shards 00–46 and 49
and F228/F235/F242, F325 and F329 examples as in F360. Check
disjointness with F360 and F370 explicitly. Reject exact F257
training hits for any 64-ID record, 96-ID query or query plus
its 32 targets.

* In source order draw a uniform interior 288-ID window per
  story of at least 290 subwords, with a separate 64-ID
  distractor cut per story of at least 194. Use seeds 3761
  and 3762. Drop blank lines, duplicate documents, repeated
  records and repeated queries. As in F360 check uniqueness
  and training exclusions at all three record offsets, though
  only gap 96 is scored. Give active stories priority.
* Keep the first 4,096 active stories and the first 22,912
  other distractors. Stop for insufficient data. Shuffle each
  collection with a stream seeded 3763. Put 256 of each in a
  separate pilot. Store the active story's first 64 IDs in
  memory, hide 96, observe 96 and predict the following 32.
* Split the 3,840 report stories into two groups of 1,920.
  Each bank holds its own group and 22,656 shared distractors.
  Run each question on both 24,576-record banks. One holds its
  correct passage, the other lacks it. For the pilot use two
  groups of 128 with 256 shared distractors. Shuffle addresses
  and query order separately with seed 3764 for the pilot and
  3765 for the report. No identity, order, support label,
  target or hidden text enters retrieval or refusal.

## Keep four finalists

Use F370's frozen step-4,096 Random model on the original 4090.
Encode 64-ID records and 96-ID queries to normalized 128-coordinate
FP16 keys. Hold the keys, partition, input order and all reader
conditions fixed. Vary how many branches survive at each level
of the balanced cosine tree. Return the four highest cosine
matches among surviving records, breaking ties by lower address.
Check visited nodes and distinct leaves per report query.

| Method | Internal nodes | Leaves | Total vectors |
|---|---:|---:|---:|
| Width 16 | 318 | 48 | 366 |
| Width 64, primary | 1,022 | 192 | 1,214 |
| Width 128 | 1,790 | 384 | 2,174 |
| Exhaustive | 0 | 24,576 | 24,576 |

For fixed widths the vector budget grows logarithmically with
bank size. Width 64 scores under 5% as many vectors as a scan.
Exhaustive ranks every record directly. **Rare** uses F360's
capped lookup for the 16 rarest matching subwords and pairs.
Count visits, distinct addresses scored, fills and storage.
Do not merge methods or assume wider lists are supersets.

Use F370's frozen BF16 F258 reader. **First** takes the highest
ranked record. **Price** selects the finalist giving the lowest
cost to the 96 observed subwords. **Guard** opens this record
only if it saves strictly more than log₂(bank size) bits over
the recent prefix alone on the last 64 observed IDs. Otherwise
keep only the 96 observed IDs. Bind all choices before scoring
targets. Put accepted passages immediately before the recent 96
with no marker. Score 32 new IDs, revealing earlier true targets.
Compare with Suffix (recent 96), Located (correct record plus
96) and Full (all preceding 256).

Measure source hits and correct openings, gains and losses from
the exhaustive ranking, and prediction costs with source present
and missing. Describe hits gained and lost from width 16 to 64,
their contribution to cost changes and remaining differences
from a scan. Time preprocessing, building, query encoding,
retrieval, pricing, refusal and actual conditional reads. Count
reader positions and storage for the tree, text, lexical lookup
and shared models. Use batched work on a shared device. Make no
isolated timing claim.

## Before report scoring

Authenticate sources. Reproduce F370 Random keys, 32 rankings,
observed pricing, refusals and continuation costs. Check pilot
assignment, self-matches, sensitivity to shifted inputs, query
order invariance, actual branch and posting limits, full-width
agreement with scans, reader alignment and first-target causality.
Direct conditional reads must equal corresponding forced reads
or Suffix. Require both Full and Located to save at least 0.02
bits over Suffix on the 256 pilot questions. Stop for failed
setup, nonfinite scores or any stage beyond 30 minutes.

## Decision

Use **width 64 versus Rare** on 3,840 paired questions. Require
all four F370 criteria.

1. A positive increase in top-four coverage with positive lower
   95% bound.
2. Present Guard savings over Rare Guard with positive lower
   95% bound.
3. Present Guard savings over Suffix at least 0.005 bits per new
   ID with positive lower 95% bound.
4. Missing-source Guard excess over Suffix below 0.005 bits per
   new ID including its upper 95% bound.

A point miss is negative. An interval miss alone is inconclusive.
Report paired coverage and prediction comparisons for other
methods including width 64 versus 16 as secondary evidence.
A claim that widening helped prediction specifically requires a
positive lower bound for present savings over width 16. Use 5,000
paired bootstrap resamples of 3,840 stories with seed 3766, keeping
the two banks fixed. No adaptive width selection. Replay saved
scores and independently audit the panel, paths, costs and paired
comparisons on CPU.
