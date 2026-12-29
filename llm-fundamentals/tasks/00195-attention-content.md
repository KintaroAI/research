# F207 · Sort completed packets by the content of their keys

**29 December 2026** · [Earlier maintenance test](00191-attention-idle.md)
· [First replay](../00178-attention-replay/README.md)

The first exception policy failed to help late reads. Can idle
work instead combine tokens that would contribute similar scores?
This is content grouping of past keys. No training or full-prefix
reclustering, and no change in the number of attention entries.

## Grouping and schedule

Repeat F203's two Dense starts, validation and report passages,
all 16 heads, 64 consecutive 128-record packet arrivals, query
at each packet end, recent two packets exact, binary merging
and 16 equally sized groups per older root. Require F203 reference
reproduction and use every prior late read. Each visible node
represents a completed interval. A cheap provisional node always
uses 16 chronological means. At each background merge transform
the 32 child representatives into 16 equal-count means. Use the
same grouping rule on 128 raw records to initialize a leaf.

Compare time order, random ordering, sorting values, and sorting
keys. Random uses a fresh deterministic permutation tied to the
range. For content sorting compute the range of each coordinate,
take the widest and split the representatives at the median with
stable ties. Repeat four levels in each node. Keep keys and values
paired and retain multiplicity. Compare on both passages and
report layer breakdown and hard rows separately. Always charge
the cost of partitioning. Do not use dense responses to assign
keys to groups.

The primary test is key sorting with F203's idle schedule of eight
packets serviced every eight arrivals. Use the same service for
value sorting and random ordering. Also test immediate key sorting,
an overloaded variant with six per gap, and provisional time only.
Report backlog, exposed roots and age, latency per packet, total
maintenance time, sorting comparisons bounded separately, and peak
persistent bytes plus bounded scratch. Exact explicit workspaces
are not required for native NumPy internals. Count K and V storage
separately from allocator, interpreter and temporary sort memory.
Read counts must be exactly those of F203. Compare the exposed
roots to a raw-range implementation with a different stable
partition routine. The fully drained key schedules must agree.

## Admission and decision

Check regenerated Time16 scores, native head references, all range
and group counts, prefix sensitivity and suffix independence. An
alternating synthetic key pattern must survive key sorting while
averaging in time damages it. Test tied keys and nonuniform values.
Stop on failed controls, nonfinite outputs or 12 minutes per command.
Use CPU single-threaded NumPy for maintenance. No closed exam.

Primary relative RMS error pooled over all 528 late queries per
report start must improve by at least 3% relative to Time16 and
random, with no more than a 5% relative increase in the 95th
percentile of individual errors versus Time16. Require a background
gain also on the subset with visible sorted roots. Flag a cost
concern if typical service per eight-packet gap exceeds ten times
the foreground time for the burst. A pass on just one start is
inconclusive, no passes negative. Evaluate the other methods
descriptively. These are repeated development passages. A winning
grouping needs verification on new passages and inside a reader.
