# F203 · Can the reader wait for idle time to preserve exceptional keys?

**29 December 2026** · [Study](../../TREE_RESEARCH.md) · [F178](../00178-attention-replay/README.md)
· [F188](../00188-search-exception/README.md) · [F196](00184-branch-cost.md)

Use the open F178 TinyStories capture on CPU. No models, fitting or
closed exam. Freeze each Dense layer's normalized Q and K and its
original V. Replay validation row 0 and report row 32 from starts 1461
and 1462. Every layer and head gets its own state. Feed 64 packets
of 128 successive records. Read the last query including itself at
each arrival, before any scheduled idle interval. This samples
4,096 causal reads. Dense scoring is external to the reader. Results
only describe attention outputs under frozen inputs.

## Same reads, different maintenance

Keep the latest two packets exact and move older packets into a
binary forest by carrying equal adjacent sizes. Every root costs
16 entries per query. The provisional root holds 16 chronological
means. A FIFO job reads one pending packet, forms eight groups
of 16 and carries through the completed forest. Each group keeps
the key farthest from its mean and its paired value, plus a mean
for the rest. For a merge compare the two child winners against the
combined mean. Earlier wins ties. Store eight full means per refined
root too. At each read use a refined root only if the entire same
range has completed. A carry crossing the frontier temporarily hides
some completed work. Count this separately. Weight votes by group
size, keeping each position represented once.

* Immediate finishes each eligible job before the next answer.
* Idle services up to eight packets after each burst of eight
  arrivals. Overload services up to six in the same gaps.
* Never keeps raw packets pending with no service. Drop frees them
  after provisional indexing and abandons refinement permanently.
* Archive follows Idle while keeping all raw K and V. In addition
  to its ordinary final answer, stream one exact read before the
  last gap. Charge that read separately. This recovers a single
  frozen head answer. Previously changed model states would require
  separate replay.

Each job has at most five parent merges here. Budget packets in
the gaps and count actual merges. After all eight gaps, drain the
remaining debt for Overload. Read the last query again for every arm.
Test equality with Immediate after draining. Compare identical
maintenance and ordinary read totals through drainage. Also report
cost at the actual deadline, extra work for Archive and lower work
without maintenance. Keep the final diagnostic separate.

The synthetic schedule check found that two jobs per gap would
leave no completed root visible on any late read. Six jobs per
gap let us measure both partial service and lapses. Require at least
six late reads with a visible refined root and six without for each
delayed schedule. Show relative error on the visible subset using
the same indices for Immediate and Never.

## What counts

Log queue length, age in arrivals since eligibility, provisional
coverage, hidden completed packets, raw bytes and cumulative peak at
each read and after each gap. The oldest pending packet arrived
two arrivals before it became eligible. Count actual FP32 K/V and
FP64 root arrays, overlapping inputs and output during carries,
and fixed explicit streaming workspace per head. Exclude caller
fixtures, answer logs, Python containers, allocator overhead and
library temporaries. These figures describe the numerical state.
Stream the extra dense read with the same workspace.

Estimate arithmetic separately for constructing means, squared key
distances, remainder means and reads. Count a scalar add, multiply,
divide or exponential as one unit. Exclude comparisons, log-count
constants, copies, indexing and scheduling. Sum 16,384 operations
per provisional packet and 4,096 per merge. For refinement use 43,904
per packet and 8,176 per merge. Reading costs 259 per entry plus one
per summary, 67 per chunk and 64 per output. Include a sensitivity
estimate removing the provisional pass from Immediate. Report
estimated raw traffic, read slots, CPU median and p95 foreground
latency, idle and drain cost and the extra read. Rotate policy order
across heads. Time single-threaded NumPy including internal counters
and excluding score logging. No production speed claim.

Fixed-width merges are linear in
total over n arrivals. Routine reads use O(log n) roots apiece.
A single exact reread adds O(n) work. Peak raw storage can be linear
even when serving only logarithmically many roots.

## Admission and decision

Verify F178 identities and shapes, causal suffix edits, every dense
reference against the native output within 1e-5, a value-sign
corruption, a known rare-key control and an independent synthetic
audit of every schedule. Stop on an invalid setup, nonfinite outputs
or 15 minutes per command. Independently reconstruct all ranges,
winner tournaments, read outputs, queues, storage and work from the
source. Require agreement within 1e-10 for FP64 answers. Verify
timing coverage only. No timing threshold.

Primary per report start is relative RMS output error over all
16 heads at packet ends 32 through 64, 528 reads per start. Each
of these Idle reads has a backlog. Use the square root of pooled
squared error over pooled squared dense output norm. Also report
per-layer error, the subset with at least 1,024 positions served
provisionally under Idle and the worst individual relative error.
Keep validation separate.

Advance Idle only if on both report starts its error is at most
0.25 and at most 0.01 above Immediate, and both Idle and Immediate
improve at least 0.001 absolute over Never. Require lower modeled
foreground work, equal work through drainage, identical final
answers and Idle peak payload at most 2.5 times Immediate. These
are pilot thresholds. If maintenance adds no value here, report that
before interpreting a close tie. Show overloaded, discarded and
retained outcomes regardless. Two reused passages cannot establish
language quality, generalization or a deployment schedule.
