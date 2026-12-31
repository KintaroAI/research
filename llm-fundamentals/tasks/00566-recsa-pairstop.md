# F578 · Stop probing once further pairs cannot change Half

Test whether [F571](../00571-recsa-pairclue/README.md)'s unordered
pair directory can give exactly the same proposals with less
resident space and fewer key comparisons. Require F571 to pass
fresh replay and audit first. Reuse all 12,288 open trials on
the two 98,304-record banks and the same frozen Half policy.
Use CPU only. No training, refit or closed data.

## Factorial comparison

Keep eight rare tags per record and the same 16 per question.
Keep the same pair allowance, half of the eight-list Sample
visit count rounded down. No output or label enters lookup.

* **Original** enumerates every unordered query pair. Reproduce
  F571's compressed rows, binary search probes, 32-bit address
  lists and full candidate order in native code.
* **Stop** uses the same array representation but tries pairs
  in descending sum of training rarity weights. Evaluate the
  whole tie group before deciding to stop. Once matched lengths
  cover the quota, no lower-weight pair can enter. Sort matched
  entries by weight, length and lexicographic IDs as before.
  Preserve midpoint subsampling of a partially read list.
* **Compact** stores one 16-bit second tag per posting beside a
  packed 24-bit address in a separate array. Replace the per-pair
  pointers with fixed subrows. For each first tag use 16 ranges
  of 625 consecutive second tags, each with a cumulative offset.
  Binary search for the contiguous run of identical second IDs.
  Probe all pairs.
* **Both** uses Compact plus Stop. This is primary.

Rebuild the directories on actual records. For every policy check
every ordered posting visit against F571 Half. Append the same
unchanged priority-ordered Sample visits. Recompute lexical ranking,
alternation with the archived tree, and both choices from identical
finalists with frozen Found. Require exact agreement on all rows.
Inherit F571's measured Shared savings only after that check.
Do not attribute a fresh forecast comparison to this study.

## Budgets

Require Both's pair directory with postings to occupy at most
65% of Original, and pooled second-tag comparisons to use at most
70% of Original. Count every binary search comparison including
misses, run boundaries and duplicates. Also require that logical
pair index bytes read do not exceed Original. Charge four bytes
per offset, two per second-tag probe and either four or three per
selected posting. Report row bounds, list bounds, sorted pair
requests, actual probes, each bank and cohort and worst cases.
Separate additional arrays, sorting work, scratch allocations
and preparation from serving. The packed format requires fewer
than 2²⁴ addresses per bank and 32-bit cumulative posting counts.

Independently time the lookup component in all four methods.
Use one pinned CPU thread, warm each path, rotate over eight
rounds per bank, and record elapsed and thread CPU times for all
6,144 questions together. Include enumerating and sorting query
pairs, dictionary access, returning addresses and counter work.
Inputs are the same query tags and visit budgets. Exclude setup,
construction, common downstream work and result checks. Report
medians, paired ratios, ranges and contention limits. Treat speed
as descriptive. This measures no end-to-end reader latency.

A miss on a resource threshold is negative. Stop if any policy
changes the original order or an upstream control fails. Retain
all negative or blocked results.

## Checks

Verify pinned archives and source order, tagged inputs, exact
original column probe counts, Half visits on both banks and both
cohorts, at least 64 total real trials, at least one changed list
under rotated requests and synthetic ties, misses, repeated tags,
saturation, zero quota and 24-bit boundaries. Require fresh replay
of all deterministic outputs and independent CPU reconstruction
of work and decisions. Reuse original timing traces for that check.
