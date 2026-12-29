# F216 · Can capitalization cues recover an old name?

**29 December 2026** · [F212 explicit requests](../00212-prompt-retry/README.md)
· [F195 paired names](../00195-tree-recall/README.md)
· [F189 ordinary text](../00189-search-transfer/README.md)
· [Budgets](../../ATTENTION_BUDGETS.md)

F212 Local recovered 91 and 90 of 128 medium-gap pairs with an explicit
request **after** the first letter. Without the request it recovered zero.
Of those 128 stories, 85 use two names with the same initial, including
78 Lily/Lucy. Even the requested late read recovered only 14 of 43
different-initial pairs on each start. Can the reader supply a useful
fraction of that assistance on its own?

## A rule that runs before scoring

Freeze F157 Dense starts 1461 and 1462. The reader receives only input
bytes. At zero-based index i ≥ 256, on seeing ASCII A–Z, open three
consecutive exact queries starting at i. Skip new triggers inside a burst.
Accept only while the number already accepted is below 2 ceil(log₂(i+1)).
Never spend future credit or reopen a skipped event. Reset per input row.
Use this rule throughout the row, including the first mention if eligible.

Compare Dense throughout and both F212 cheap paths. Local reads the
current and preceding 128-byte blocks. Search is F189 Key with 32-byte
tiles. Run each cheap path with four policies.

* Base does no extra work.
* Auto uses the observed capital immediately.
* Delay64 translates **the same accepted starts** by 64 queries.
* Delay1 shifts them by one, testing whether missing the first chance
  matters. Its bursts overlap Auto's in time.

Offsets apply after selection. Clip beyond the right edge, never wrap,
and keep a distinct slot for each scheduled query. Use the same allocated
rectangle for all three gated policies. Report dropped reads and real,
padded and score-relevant work separately. A late burst can land in
padding or after the answer. Delay64 controls allocated work and timing
of access, not the number of reads that can affect the answer.

At every layer compute the cheap path, replacing selected attention
outputs before projection with exact causal reads of that layer's own
stored keys and values. States at earlier positions stay approximate.
Recompute through all four layers for each arm. The observed capital can trigger a read for the **next** byte, never
its own probability. Three such queries cover the remaining letters
of all these candidates. A fourth would come after the last score.

## Work and scope

For length n use at most B = 2 ceil(log₂ n) starts. A batched minimum
over eligible indices finds each next start after the previous three
queries and the prefix where that credit first exists. Charge n byte
checks, B × n candidate lanes per row once per forward and 3B × n
extra attention slots per head and layer, including dummy slots. A
one-pass counter is the independent reference. Report useful prefix
pairs, the full allocated rectangles, routine search work, cache size,
wall time and peak memory. This retains O(n log n) total attention and
selection work at fixed width with linear raw K/V storage. No speed
claim or free global attention on demand.

## Measurement and decision

Use all F212 medium (256–511 bytes) and far (640+ bytes) stories, 128
each, padded to 2048. For each earlier name score both complete candidates
by summing their teacher-forced next-byte log probabilities. A paired
win requires both strict preferences to follow the first mention.
Count all stories even if no trigger fires. Report full-name, first-byte
and subsequent-byte wins by gap, initial agreement and literal name pair.
Report the first discriminating byte and the costs in bits of the
matching name, its initial and the competing name. Same-initial
first-byte ties carry no retrieval evidence. Suffix probabilities
are conditional on each candidate's own initial. Inspect how often
an exact query actually coincides with the scored bytes. F212's
source limitation remains. The earlier spelling in 124/128 medium
stories ends within the first 256 bytes of full Local access.

Primary on **each** start, Local Auto must

* reach 80% of F212 Local Late's medium paired count overall and 75%
  on the 43 different-initial pairs, at least 11 of 43,
* beat both Local Base and Delay64 with a positive lower 95% paired
  bootstrap bound on all medium stories and a positive observed gain
  on the different-initial subset,
* add no more than 0.005 bits per byte vs Local Base over all 32 F189
  report windows of 8192 bytes each.

Use 5,000 shared whole-story draws with seed 216. Both starts passing
means success, one is inconclusive and neither is negative. Report Search,
Delay1, far gaps, Dense and prior requested comparisons descriptively.
For ordinary text report all targets, the same Auto-selected targets in
every arm by burst offset, and the remainder. Include eligible uppercase
positions even when the cap is exhausted, and count starts by quarter
to expose early depletion. These are familiar open tests.
A pass means partial help completing proper nouns given the observed
prefix. It would establish neither generation of the initial nor general
recall on unseen material.

## Admission and stopping

Reproduce F212 paired outcomes and scores for Dense and both Base arms.
Recover the first F189 Dense and Key window. On the actual streams verify
the entire gate against an independent online counter. On pilots alter
unseen letters and padding, check prediction invariance before the edit
and sensitivity afterwards, compare exact reads with direct causal sums
and check independent scoring for both tasks. Verify full scores by
fresh forward passes and audit schedules, accounting and decisions from
the saved arrays. Stop on failed admission, nonfinite values, disagreement
or 15 minutes per command. No training or closed exam.
