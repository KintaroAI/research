# 00050 · Can a temporary branch earn more time?

**2026-12-27** · [F00063](../00063-longer-comparison/README.md)

Launching a copy at every position in F00061 solved the sensitivity to
timing on the original and shifted schedules. It missed a change on an
additional shuffle. Try **32 excerpts per copy** instead of 16. The extra
history might distinguish a persistent switch. It also lets a misleading
sequence keep accumulating evidence and doubles the number of competitors.

## Keep everything else fixed

Start a new conditional transition table every excerpt after 128, initialized
with the same distribution as the continuing table and mass 512. Use
F00060's 27-symbol inputs, counts and scoring rule. The first copy to save
more than 64 bits in its first 32 updates triggers the only alarm. Require
no source labels, neural checkpoints, boundary information or replayed text.
Read once from the same original training text and use only past counts.
For each score check that limiting ages to 16 recreates the earlier detector.

## Decision

1. Require the alarm in the first 32 new excerpts, never earlier, in all
   38 F00061 schedules including the missed reverse switch at seed 2791.
2. If all pass, test four previously unused permutations, seeds 2811,
   2821, 2831 and 2841. Each sets the S order, with the following seed
   for G. Check both directions and require all eight changes on time.
3. If both stages pass, run the F00061 diagnostic schedules of unshuffled
   text and switches between related G and H story sources. Report all
   failures on these tests. They measure limits beyond shuffled SG and GS.

Stop before each unopened stage on any failure. Require the two shuffled
stages to pass before proposing a training trial on shuffled excerpts.
Report memory, delay and the age of the triggering copy. Verify against
a separate batch implementation using cumulative counts on the raw text,
including the first crossing and all individual cumulative scores. Repeat
the entire sequence. No tuning or new training.
