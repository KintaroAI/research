# F460 · Close part of a page while arrivals continue

[F455](../00455-subword-runfair/README.md) found that a
completed content page approached the static reader, but on
a half-written page the newest records went unvisited in
27% of queries. A proportional quota mostly fixed exposure.
Finishing larger content groups helped actual predictions
more on the full bank. Isolate intermediate group closure
on exactly the same records, then test transfer to separate
stories and previously unused target positions.

## Separate sources, new questions

Use the two F386 open banks. Verify that every canonical
document is disjoint from the F376 documents used by F451
and F455. F386's original windows were used in earlier
retrieval experiments. Keep their addresses and distractors,
but construct a new test using the final 352 subwords of
each eligible story, requiring at least 354 available.
The final 32 targets must begin at or after the end of the
entire original 288-subword F386 window. Keep the preceding
96 observed subwords, omit 96, then store the earlier 128.
Record the subgroup where all 128 new observation and
target positions are outside the previous window. The
source or recent words may overlap earlier work elsewhere.
This is an open development transfer, with a shift to story
endings. No closed exam or training.

Before looking at forecast quality, reject paragraph breaks,
duplicate sources or queries, repeated target strings from
previous F376 or F386 questions and exact F257 training hits
for either 64-subword source half, the query, query plus
target or the last 32 targets. Require that the stored final
64 IDs are unique across active queries and absent from all
distractors. Retain unselected stories in their original F386
gap-32 records as distractors. Restore the same-story earlier
half for fillers as in F432. Use the first 96 eligible F386
pilot documents for setup and the first 960 eligible original
records per bank for measurement, in their saved randomized
order. If necessary reduce the latter to the largest matched
multiple of 64 per bank with at least 896 in each. Preliminary
length screening alone found 125, 1,001 and 984 possibilities.
Stop on insufficient stories or fewer than 500 wholly new
observations with targets outside the original window.

## Methods and boundaries

Each bank receives 24,576 exact records in 64 chunks of 384.
Keep the same F370 summed keys, F258 reader, deployment costs,
chronological IDs and one global beam of width 64. Keep F455's
fixed decision thresholds. One unit of maintenance closes
a group by rebuilding its content tree directly from immutable
keys, independently of any earlier internal orders.

* **Pages** closes each chunk and each aligned group of 16
  chunks. Link the rest chronologically.
* **Half** also closes each aligned group of eight. This
  changes only a half-filled page. At complete pages it must
  match Pages exactly, including all forecast costs.
* **Cap** additionally closes each aligned group of 32.
  Never repartition a larger range. Its content build sizes
  are fixed at 384, 3,072, 6,144 and 12,288 records.
* **Catch** is F455's eager merge, rebuilding at every size
  while stopping short of the complete bank. Cap must match
  Catch exactly at 56 and 64 chunks. At 52 and 60 the last
  four chunks in Cap stay separate, while Catch also closes
  that group. Compare the same cases within each boundary.
* **Static** rebuilds the full hierarchy once at the last
  snapshot as in F447.

Before the new comparison restore F455's old stream and
confirm the expected identities on its actual records.
Measure the new stream at 52, 56, 60 and 64 chunks, always
asking both banks every question. Score paired histories
whose true source has arrived. Also follow the same four
chunks first seen at 52 through all four snapshots. Report
exposure, reached records, finalists, winners, displacements
and predictive savings over recent context including the
newest four chunks at each boundary. Do not pool different
boundaries as independent observations.

Reveal targets only after all routes and prices are locked.
Use the two top candidates, archive all choices, then score
the soft mixture with Recent. All matched comparisons pay
the same actual search count and 1,302 logical reader
positions at a given prefix. Use full batches through
padding and reverse the order for replay. Charge every
artificial copy but never score one in a mean.

## Registered decisions

Use whole-story paired resampling with 5,000 draws at each
boundary and percentile limits at 2.5 and 97.5. Seed each
panel with 4600 plus the completed chunk count. For the
half-page subgroups draw within the affected and earlier
groups with seeds 4657 and 4658 respectively. Keep both
banks and all methods together. State each decision
separately. A point failure is negative. An interval
failure alone is inconclusive.

1. **Local effect at 56.** Compare Half with Pages on true
   source positions in chunks 48 through 55, zero-based.
   Require at least five percentage points higher true
   finalist coverage with a positive lower bound. Require
   positive present savings over Pages on that same group,
   including the lower bound. Among earlier sources keep
   the finalist rate within two percentage points and
   five points at the lower bound. On all 56-chunk cases
   require missing-source savings over Recent and over
   Pages above −.001 including the lower bounds. A better
   address alone is insufficient.
2. **Transfer at 64.** Compare Cap with Static under the
   F455 limits. Retain 95% of Static's mean present savings
   over Recent and 90% at the paired lower bound. Keep
   coverage within two points at the mean, five at the
   lower bound. Require missing savings over Recent and
   Static above −.001 including lower bounds. Require at
   most one quarter the projections in F451's every-flush
   reset and less than Catch on the same stream. Confirm
   nontrivial Static utility of at least .010 bits saved
   with a positive lower bound before interpreting retention.
   If it misses this prerequisite label transfer inconclusive.

Other contrasts and the wholly new observation subgroup
are descriptive. Do not change beam schedules during this
experiment. Count construction work and worst flushes,
retained and temporary arrays, sorting, aggregate updates
and actual query comparisons. Measure at least three CPU
build and search orders per bank after warmup. Distinguish
total maintenance and query scaling at fixed widths from
practical timing. The GPU is shared and no reader timing
claim is planned.

## Qualification

Verify F455 and earlier artifacts, model states, exact IDs,
canonical disjointness, target positions, both support
conditions, eligible counts and critical subgroups before
the comparison. Require at least 180 affected stories at
56 and 60 recent stories at every snapshot. On new pilot
questions the known source must save .02 bits over both
recent and rotated inputs. Damage later answers and hidden
text to verify causality. Check actual partial streams,
beam cost and exhaustive rankings, prefix identity and
unaltered older records, the registered limits, retained
copies and the earlier F455 placements and forecasts.
Stop on qualification or reproducibility failure. Perform
fresh reversed replay and independently reconstruct source
origins, support, index and search, reader mixture, costs,
intervals and verdicts on CPU.
