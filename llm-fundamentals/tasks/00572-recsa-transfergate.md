# F584 · Transfer the return detector to different stories

[F582](../00582-recsa-changeprice/README.md) retained 83% on the
previously opened F579 panel. The lower bound crossed 80%. Test the
same claim on a different shard, without fitting or recalibrating.

Take open TinyStories shard 44. Encode the first 9,000 distinct
nonempty stripped stories individually in order, deduplicating
by case and whitespace as in F146. Use frozen F257 subwords and
join with one double-newline ID. Register the stream and token hashes.
Report exact 128-ID overlaps with F257 train and report and F564
target endings as diagnostics. Keep all rows. The shard is distinct
from F257 training and F564 stories, but open for research.

Repeat [F579](00567-recsa-permute.md) starting at ID 65,536 with
six permutations of 384 offsets using seed 5841. This gives 2,304
windows, plus the same separate 32 preceding pilot windows. Compare
the first 128 returning targets after moving their preceding 128 IDs
4,096 positions back, the same with that source replaced and the
unedited original. Preserve the F579 comparisons, clock phases,
cost definitions and paired circular 64-window bootstrap with 5,000
draws and seed 5792. Count actual policy requests including the part
of each 512-ID window outside the scored interval. These are replayed
requests, so they give no direct measure of wall time.

Add four F582 schedules using archived weights and cutoffs. Detect
is primary. Peak, Total and Suffix20 are diagnostics. Require .005
bits per target over Never under interruption and .005 after subtracting
the same savings on Removed, each with positive lower 95% endpoint.
Also require positive Original net benefit, 80% of that benefit,
at most 25% of Original intact requests and at most .002 extra bits
per intact target relative to Anchor. Require nonnegative lower
paired margins for these limits. A point failure is negative,
an interval failure alone inconclusive. Use the frozen score
definitions from F579 for all schedules. No new model or closed exam.

Verify inputs and alignment, known-address ability, suffix perturbation,
call timing and decision fixtures before forecasting. Require matching
fresh predictions and an independent CPU check of the stream, costs,
decisions, calls, selected paths, voting histories and intervals.
