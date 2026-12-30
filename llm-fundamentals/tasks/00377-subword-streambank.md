# F389 · Frozen retrieval at unannounced distances in a rolling bank

[F386](../00386-subword-confirm/README.md) confirmed the two
candidate reader on a new bank at one trained interruption length.
Do the same search and refusal rules still help amid changing
memory contents, variable missing text and intervening writes?
Reuse the two open archives explicitly. No policy changes or
training. Keep the closed exam sealed.

## Three isolated replays of one chronological schedule

Use F386's 3,840 active report stories. In each 288-ID window
keep the observed query at [160, 256), predict [256, 288) and
store only [96−g, 160−g) for a gap g of 0, 32 or 96 subwords.
The query and targets are identical across gaps. No indexing of
alternative offsets or additional text from the same story.

* Form two 24,576-record FIFO banks initially filled with the
  same distractor records. Use a total of 43,008 distinct
  distractors drawn only from [F376](../00376-subword-width/README.md)
  and F386's report distractors. Require no duplicate document
  or complete 64-ID passage, including the three active offsets.
  Shuffle the distractor pool and take the first qualifying
  records. Preserve all earlier canonical and training exclusions.
* Each of four writing waves adds 480 active records per bank
  and 3,072 common distractors. Two further waves add only 3,072
  common distractors each. Independently shuffle new records
  within each bank and wave. Evict the oldest entries after
  every insertion. Keep oldest-to-newest address order. No
  access to later writes or to evicted records. Rebuild the
  indexes from the live windows only.
* Ask half the queries belonging to each wave immediately
  after its writes. Ask the other half two waves later, after
  at least 6,144 additional writes. Every query is asked once
  on each bank. It has one true record in the first or second
  bank and none in the other. Independently shuffle query
  order per bank and wave. Do not write queried text or
  predictions into the banks.
* Use a random permutation of active stories to assign equal
  counts to bank of origin, writing wave, delay and baseline
  gap. Use seeds 3891 for report and 3892 for pilot. Rotate
  the assigned gap one place at a time through (0, 32, 96),
  replaying the **same schedule** from the beginning twice
  more. For every wave in every report replay the three gaps
  are equally represented. Each story has one trial per gap
  per bank. Keep the three replays isolated with separate
  live records, indexes and choices. Never combine them for
  search or scoring. Combine only completed outcomes by story.
* Pilot with F386's separate 256 active pilot stories and 480
  distinct pilot distractors from F376 and F386. Use banks of
  384, add 32 active passages per bank per writing wave and 16
  shared distractors per wave. Balance the baseline gaps to
  within one in each group. Run all three isolated rotations.

No retrieval or acceptance input may identify origin, wave,
schedule position, true address, gap, delay or source availability.
A bank's live record order is visible for indexing and tie breaking.
The only recency shortcut counts how often the true record
is among the two or four newest.

## Freeze the checks

Keep all six [F386](../00386-subword-confirm/README.md) rules
including their original F360 fits, seed 3801 thresholds,
F370 Random step 4,096 retriever and F258 reader. Use their
original RTX 4090.

* Two and Four search the learned tree at width 64. Rare2
  and Rare4 search the capped literal index. All retrieve
  four ranked records. Physically price the first two or all
  four according to the rule. The candidate that minimizes
  query cost wins, with ties in retrieval order.
* Decide from the winning savings over the recent prefix on
  the last 64 observed IDs, and price advantage over the
  runner-up on all 96. Joint4 and Initial4 also use cosine
  and its margin with trained or step-zero keys, respectively.
  They replay Four's selections and forced reads.
* Fix every decision in the current wave before predicting
  any of its 32 new subwords. Reveal earlier target IDs only.
  Physically run Two, Four, Rare2 and Rare4 with or without
  the chosen record according to their decisions. Reproduce
  these results via forced reads and Suffix, which uses the
  observed 96 alone. Also score Full with the preceding 256
  and Located with just the correct record and query.
* Report actual reader positions, elapsed stages, index rebuild
  costs, branch scores, literal visits and openings. Charge all
  rebuilds. Do not claim incremental index performance.

## Check before scoring

Authenticate F376 and F386 and verify F386 checks, logits-derived
costs and decisions on 32 archived trials. Verify open-source
identities, record and query uniqueness, disjoint pilot and
report roles and prior training exclusions. Reconstruct all
schedules independently, checking chronological writes,
evictions, address order, gap and delay balance, source
multiplicity, pairing and reset across rotations.

Test exact self-matches, displaced queries, lexical rankings,
query order invariance and full-width tree recovery. Verify
price and decision alignment, scoring causality, actual
conditional reads and costs. Require pilot savings of at least
0.02 bits over Suffix by Full and by Located at **each** of the
three gaps. Stop for any failed prerequisite, nonfinite loss,
changed weights or a stage over 35 minutes. Repeat the main
run and independently check on CPU the schedules, live keys,
visited branches, rankings, choices, outcomes, costs and intervals.

## Primary decision

At **each** gap, Two must save at least 0.010 bits per new ID
over Suffix on the present trials, with lower 95% bound above
zero. Its missing-source extra cost over Suffix must be below
0.005 bits including the upper bound. Success requires all
three gaps. A point miss is negative and an interval miss
alone is inconclusive. No pooling of easy and hard cases to
pass this test.

Use 5,000 paired bootstrap resamples of the 3,840 stories with
seed 3893. Keep each story's paired trials and rotations
together. Hold schedules, banks and rules fixed. For any
aggregate average within story first. The primary comparison
tests transfer of the fixed rule on previously seen open text.
The stories cannot establish independent replication.

Secondary comparisons by gap include Two versus Four's 85%
retention floor and cost, tree versus literal coverage and
prediction at both budgets, Joint4 versus Four and Initial4
on missing harm and present savings, and the two writing
delays separately. Treat these as descriptive. The delays
use distinct randomized groups of stories.
