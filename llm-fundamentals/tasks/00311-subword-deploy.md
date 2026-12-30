# F323 · Does better copying help the reader act on a changed name?

[F293](../00293-subword-prefix/README.md) recovered 333 of
512 name changes when unpacking Mean messages before prediction.
The exact text got 374. [F301](../00301-subword-retrieve/README.md)
found a separate search problem. Does [F314 Eight](../00314-subword-dose/README.md)
solve the first problem? Repeat descriptively with [F320 Dual](../00320-subword-tworeaders/README.md).
These are adaptive, repeated open probes. Keep the exam sealed.

## Hold the language reader and addresses fixed

Use F293's 2,048 natural histories and 512 pairs of histories
identical except for one edited name. Leave the last 32 IDs
intact. Send each earlier block of 64 through F263 Mean, F314
Eight or F320 Dual. Keep only the two FP16 root vectors. Reopen
as text, taking each argmax, before calling frozen F258 Dense.
No training. Test all eight packets, the two blocks at F301
Both's archived addresses, the last two and, for names only,
two including the true cue block supplied by the test. The
same addresses go to every writer. Exact recent text and F301
Both readouts are pre-existing reference runs. Opening every
packet measures information survival and saves no positions.
Count 1,024 bytes per root plus separate keys if used.

Use F301 scoring. A name counts only when both edited versions
favor the corresponding option. Report copied cue pairs,
extra changes and the full reader successes preserved, checking
for the effect of switching addresses where applicable. Score
32 natural targets causally, including earlier true tokens only.

## Decision

Require Eight with all eight blocks to improve paired wins over
Mean by at least three percentage points with positive lower
95% bound. Also require lower bounds above minus five points
against exact full text in name accuracy and above minus 0.01
in bits saved per natural target. For a separate practical test,
require Eight at the two Both addresses to beat two exact recent
blocks on names with positive lower bound, losing less than
0.01 bits at the lower bound for bits saved. Compare also to
F301 Both reading its own packets. Use F301's 5,000 paired
resamples over intact rows or name pairs, seed 2931, restarting
for each metric. Secondary comparisons are descriptive.

## Controls

Bind all prior hashes, confirm original histories, address
archive and future masking, reproduce F293's text baselines,
Mean packets, recovered IDs and reader decisions on the 4090.
Erase source buffers and reopen selected packets separately.
Check model immutability, run again in a new process, recount
on CPU. Stop if any control fails, arrays or scores differ,
nonfinite values appear or a command takes over 20 minutes.
