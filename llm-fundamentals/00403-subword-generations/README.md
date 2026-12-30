# F403 · Keeping the first writer protected all three message generations

**Latest missed the retention target. First passed.**
[Plan](../tasks/00391-subword-generations.md) · [Checks](../tasks/00391-subword-generations.json)
· [Training](../dev/subword_generations.py) · [Comparisons](../dev/generation_probe.py)
· [Tests](../dev/test_subword_generations.py) · [CPU recount](../dev/audit403.py)
· Source `67dfee5a` · [Verified scores](/home/user/data/research/llm-fundamentals/exp_00403/001_generations/verified.json)

**Replacing the original writer snapshot with the latest one broke
199 of 1,920 previously readable messages from the oldest archive.**
Keeping the original snapshot broke 19. Both methods also repaired
some previously incorrect reads. The final totals were **1,757
versus 1,946** exact reads of the same 2,048 old messages.

Practicing the original format also preserved the intermediate archive
and improved ordering at both resolutions. If keeping one snapshot
for this second update, keep the first writer.

## What the reader practiced

Call [F354 Split](../00354-subword-relative/README.md) generation
zero and [F396 Practice](../00396-subword-stableforecast/README.md)
generation one. Start both runs from the complete generation one
checkpoint, including the moving teacher, with a fresh optimizer.
The two runs differ only in the frozen writer that supplied an
extra reading exercise on current text.

* **Latest** uses the generation one writer.
* **First** keeps the original generation zero writer.

Both used 196,608 windows of 128 training subwords. We excluded every
start position from the previous extension, with the same boundary
checks as [F373](../00373-subword-scales/README.md). Overlapping
windows and shared stories were possible. The copier received
64-subword halves with eight random replacements. The extra exercise
used the same altered input, passed only the frozen writer's root
to the live decoder and added 0.25 times its token cross entropy.
Forecasts on clean text weighted 16- and 32-subword pieces equally.
No archived examples, prior messages or version labels entered the
training loss.

## Read all three formats with one updated decoder

The oldest and middle archives are the two unchanged sets of roots
from F396. The fresh row uses the updated model to write new roots
for the same records. Each exact read requires all 64 subwords.
A loss breaks a previously correct read. A repair fixes a previously
incorrect one. Compare each archive to its read by generation one,
which recovered 1,920 oldest and 1,900 middle records. Fresh writes
also use the 1,900 generation one fresh reads as their reference.

| Snapshot | Roots | Exact / 2,048 | Exact | Lost | Repaired | Subwords correct | Change in exact, points [95% interval] |
|---|---|---:|---:|---:|---:|---:|---:|
| Latest | Oldest | 1,757 | 85.79% | 199 | 36 | 99.742% | −7.96 [−9.42, −6.59] |
| Latest | Middle | 1,935 | 94.48% | 26 | 61 | 99.895% | +1.71 [0.83, 2.64] |
| Latest | Fresh | 1,930 | 94.24% | 35 | 65 | 99.890% | +1.46 [0.54, 2.39] |
| First | Oldest | 1,946 | 95.02% | 19 | 45 | 99.900% | +1.27 [0.49, 2.05] |
| First | Middle | 1,914 | 93.46% | 28 | 42 | 99.877% | +0.68 [−0.10, 1.51] |
| First | Fresh | 1,949 | 95.17% | 25 | 74 | 99.902% | +2.39 [1.46, 3.37] |

Both cleared the 85% exact-read floor for every generation. Latest
failed the separate requirement to stay within five percentage points
of the previous oldest-archive score. Its 99.742% subword accuracy
conceals a decline from 93.75% to 85.79% in complete records.

Comparing **Latest minus First** directly gives **−9.23 points
[−10.64, −7.86]** on the oldest archive, +1.03 [0.29, 1.76] on the
middle archive and −0.93 [−1.66, −0.24] on fresh writes.

## Did protecting the first format limit forecasting?

Both runs improved on generation one for touching pieces. Each score
requires placing four fragments in the correct order on 8,192 open
examples. The gap panels omit 16 subwords at each join. Random order
averages 4.17%. Differences in brackets use paired 95% intervals.

| Four pieces | Generation one | Latest | First | Latest minus First, points [95% interval] |
|---|---:|---:|---:|---:|
| Touching 16 | 62.93% | 67.68% | 67.93% | −0.26 [−0.49, −0.02] |
| Touching 32 | 50.38% | 58.03% | 58.25% | −0.22 [−0.54, 0.12] |
| Gapped 16 | 6.64% | 6.91% | 6.87% | +0.04 [−0.11, 0.18] |
| Gapped 32 | 10.28% | 11.13% | 11.04% | +0.10 [−0.12, 0.32] |

Latest improved by 4.75 points [4.08, 5.42] on touching short pieces
and 7.65 [6.84, 8.50] on touching long pieces. First improved by
5.00 [4.33, 5.66] and 7.87 [7.06, 8.70]. Both passed the 45% short
and 40% long thresholds and the five-point retention rule. Recovery
across gaps stayed weak.

## Scope and verification

This covers two updates on related text, one training stream and
reused open panels. It leaves open whether a single original writer
will protect later intermediate versions or survive a change of domain.
Reading an already selected root is separate from finding it by search,
as [F406](../00406-subword-keydrift/README.md) shows.

Use the [Makefile](Makefile) with the F396 archive and its dependencies
on GPU 0, a 3090. Start with a fresh `OUT`, run `make test preflight`,
check admission, then run `make run verify`. The setup reproduced both
F396 archives, their reads and all four forecast arrays. Cycling the
first 512 roots by one record in each archive reduced exact recovery
below 1%. Loss, gradient, optimizer and frozen snapshot checks passed.

Both arms completed 12,288 updates. Validation subword accuracy exceeded
90% at both 2,048 and 4,096 steps, clearing the early stop. Training
took 808 seconds for Latest and 784 for First. Seeds 4031 and 4032
set training starts and replacements. Paired intervals use 5,000 draws,
resampling records with seed 4033 for copying and stories with seed
3592 for ordering. Fresh-process checkpoint evaluation matched every
saved array. The independent CPU recount verified the archives,
training loss components, orders, paired intervals and both decisions.
