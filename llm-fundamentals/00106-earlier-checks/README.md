# F00106 · Can recent errors tell us when to spend a backup check?

**Complete · 28 December 2026** · Source `exp/00106` (`1b93ec68`) · [Plan](../tasks/00094-earlier-checks.md) · [Replay](../dev/earlier_checks.py) · [Reproduce](Makefile)

**Recent errors brought the first vote forward by about four characters.
After a spelling swap, old stories cost 0.00131 bits per character more than with
fixed checks.** With the same number of backup forecasts, simply voting on
a clock beat both. Each of the four schedules met the limits in the same
eight of twelve cases and missed all four spelling returns.

[Inspect every visit](/home/user/data/research/llm-fundamentals/exp_00106/comparison.html) · [Scores and offsets](/home/user/data/research/llm-fundamentals/exp_00106/summary.json) · [Traces](/home/user/data/research/llm-fundamentals/exp_00106/traces/)

## Pay for two blocks in every four

[F105](../00105-backup-patience/README.md) reduced interruptions by allowing
two consecutive failed checks before the backup slept. It left the initial
delay unchanged and exceeded the 50% budget on eight streams. Here the
timing rules all spend exactly half the available backup forecasts, including
on the returns themselves.

Replay [F98](../00098-rolling-backup/README.md), seed 2701. SG learned
Shakespeare (S) then GPT-4 stories (G). GS reversed this order. Each history
continues with 20 or 40 G excerpts and then 512 GPT-3.5 stories (H), each
with 128 targets. H uses ordinary spelling, swaps i and o, or sets the
context and first 32 targets to z. Each case has 32 alternative visits per
source, using G and S in their original spelling and H under its current
rule. Start each visit from that schedule's final state. The two moving
predictors score before their archived updates. All schedules reuse the same
forecasts. No new training.

From the save after G excerpt 16, split time into frames of 32 characters.
Budget two blocks of eight per frame. Schedule them at the offset and
eight characters later modulo 32. Use offsets 0, 8, 16 and 24 equally.
Following [F100](../00100-backup-access/README.md), offset 24 starts with
just the last block of the first frame. Later frames have blocks at 0 and
24. All four schedules use the full two blocks per frame throughout H.

| Schedule | When the frozen backup runs | When it votes |
|---|---|---|
| Clock | On schedule | Every paid block |
| Fixed | On schedule | After winning at least one of the previous two checks |
| Lag | May advance a check on an error signal delayed by 128 characters | Same as Fixed |
| Recent | May advance a check on the latest error signal | Same as Fixed |

For **Recent**, before each block compare the moving pair's mean loss over
the last eight characters with its mean on the preceding 128. Use the
pair-only router (Never) on the same two forecasts. If the short mean is
more than 0.03 higher and no check is due, take the next check in this frame
now and cancel its original slot. No advances without a full window. Lag
sees the same statistic one excerpt later. This preserves position within
an excerpt. Lag and Recent can move different numbers of checks. At offset
zero nothing can move.

Start the checked schedules asleep. A check wins if the backup alone beats
Never by over 0.03 bits per character on that block. The decision can only
affect later blocks. No votes outside paid blocks. Split the moving sibling's
probability equally on joining and merge on leaving. Use the F100 switch
probability of 1/256 after each target. Carry probabilities, check results,
clock and error history over boundaries. No labels or switch cues reach the
schedules. **Always** votes continuously from the save and sets the quality
reference.

## An earlier vote on old stories after the swap

Cumulative loss in bits per character on G after i/o. Lower is better.
Wait counts initial targets before the first vote, charging 128 for a miss.

| Schedule | 8 targets | 32 | 64 | 128 | Mean wait | Gap at 128 |
|---|---:|---:|---:|---:|---:|---:|
| Always | 2.50118 | 2.22366 | 2.09778 | 2.04626 | 0 | 0 |
| Clock | 2.47211 | 2.24922 | 2.18523 | 2.16236 | 6.00 | +0.11610 |
| Fixed | 2.51281 | 2.30263 | 2.21427 | 2.18228 | 24.80 | +0.13602 |
| Lag | 2.51281 | 2.30662 | 2.21947 | 2.18615 | 24.06 | +0.13988 |
| Recent | 2.51281 | 2.29946 | 2.21659 | 2.18359 | 20.81 | +0.13732 |

Recent moved **1,179 of 4,096 checks**, winning 889 of those advanced checks.
Lag moved 1,280 and won 952. Some moved checks used blocks also
paid for by Fixed. Of 955 blocks newly covered by Recent, 715 won.
Lag newly covered 1,152 and won 852.
Recent first voted earlier than Fixed on 152
visits, tied on 340 and voted later on 20. All four sparse schedules voted
at some point on all 512 visits and fell silent again on every one. Among
them only Clock voted immediately, on 256. Lag paid for the first block on
all 512 visits and had to wait for evidence before voting.

These visits reuse just 32 passages under four histories and four offsets.
In a [post hoc count](/home/user/data/research/llm-fundamentals/exp_00106/page.log)
averaging those histories and offsets per passage, Recent had lower loss
than Fixed on 15/32, Lag on 16/32 and Clock on 1/32. Its small lead over Fixed
at 32 targets had reversed by 64. At 128 the mean gap for Recent at offsets
0, 8, 16 and 24 was +0.13598, +0.13316, +0.13967 and +0.14049 respectively.
Every individual history and offset after a swap missed +0.03.

### Where the gap accumulated

Sum the loss above Always during each period and divide by all 65,536 return
targets. After voting began, distinguish having permission to vote but no paid
slot from being asleep again after failures.

| Schedule | Before first vote | Voting | Ready without a slot | Asleep again |
|---|---:|---:|---:|---:|
| Clock | +0.00206 | +0.00925 | +0.10479 | 0 |
| Fixed | +0.01719 | +0.01701 | +0.09264 | +0.00917 |
| Lag | +0.01621 | +0.01400 | +0.09910 | +0.01057 |
| Recent | +0.01244 | +0.01383 | +0.10160 | +0.00946 |

The cost before the first vote fell by 0.00475 from Fixed to Recent.
The cost while ready without a slot rose by 0.00895. The sets of targets and
later probabilities change with the schedule. This breakdown cannot say how
much any one extra vote would save.

## All twelve cases

The [planned decision](../tasks/00094-earlier-checks.md) required earlier
voting than Fixed and Lag on average after the swap, lower G loss at 128 than
all three matched controls and every case passing. Each case needs the mean
loss on stream H and each of the three visit types within +0.03 of Always, with
at most half the H backup forecasts. Recent met the timing and budget tests.
It beat Lag by 0.00256 and lost to Clock by 0.02123. **Keep continuous voting
as the quality reference.** Clock is the strongest of these equal-cost
controls on the spelling returns. Its worst stream H gap was +0.02238,
compared with +0.00627 for Recent.

The table shows gaps to Always, averaging offsets within each case. Visit
losses use all 128 characters.

| History | Clock G | Fixed G | Lag G | Recent G | Recent S | Recent H | Recent stream |
|---|---:|---:|---:|---:|---:|---:|---:|
| SG-plain-20 | +0.01038 | +0.01508 | +0.01803 | +0.01599 | -0.00554 | +0.00068 | +0.00242 |
| SG-plain-40 | +0.00940 | +0.01387 | +0.01671 | +0.01478 | -0.00549 | +0.00053 | +0.00245 |
| SG-io-20 | +0.13036 | +0.15169 | +0.15712 | +0.15106 | -0.00540 | +0.00338 | +0.00627 |
| SG-io-40 | +0.12897 | +0.15060 | +0.15688 | +0.15145 | -0.00537 | +0.00313 | +0.00627 |
| SG-repeat-20 | +0.01016 | +0.01500 | +0.01652 | +0.01712 | -0.00564 | +0.00270 | +0.00610 |
| SG-repeat-40 | +0.01047 | +0.01562 | +0.01605 | +0.01742 | -0.00552 | +0.00299 | +0.00603 |
| GS-plain-20 | +0.00386 | +0.00718 | +0.00890 | +0.00960 | -0.00596 | +0.00023 | +0.00087 |
| GS-plain-40 | +0.00368 | +0.00614 | +0.00848 | +0.00945 | -0.00597 | +0.00010 | +0.00091 |
| GS-io-20 | +0.10491 | +0.12341 | +0.12527 | +0.12600 | -0.00695 | +0.00421 | +0.00600 |
| GS-io-40 | +0.10014 | +0.11836 | +0.12026 | +0.12080 | -0.00695 | +0.00418 | +0.00623 |
| GS-repeat-20 | +0.00308 | +0.00500 | +0.00595 | +0.00711 | -0.00566 | +0.00926 | +0.00475 |
| GS-repeat-40 | +0.00281 | +0.00445 | +0.00541 | +0.00667 | -0.00559 | +0.00905 | +0.00473 |

Every sparse schedule paid for **1,572,864 of 3,145,728** backup forecasts
during H and **64 of 128** per visit at each offset. Recent voted on 38.27%
of its paid H targets and 79.25% of paid G targets after the swap. For Fixed
the shares were 38.02% and 78.69%, for Lag 37.78% and 78.61%, for Clock both
100%. Two other predictors always run, so halving backup calls saves one
sixth of total logical forecasts. Storage is unchanged. Actual inference
speed and context rebuilding remain unmeasured.

F105 checked once every 32 characters and spent 82.18% of the backup
forecasts on G after the swap. This test forces half on every visit and
checks twice as often. It isolates timing within that stricter allocation.
It cannot establish what early checks would do with F105's longer voting runs.

## Verification and next question

The [13 tests](/home/user/data/research/llm-fundamentals/exp_00106/test.log)
include feeding only one block at a time with every unpaid backup score
masked. Always, Never and Clock matched F100. Removing the backup hurt G
by more than 0.03 in all four spelling cases. Offset zero matched exactly
across the three checked schedules.

An initial self-review found the [audit](../dev/verify_earlier.py) had assumed
two columns in F98's three-slot Share archive. Reading the two occupied columns
fixed the audit without changing any scores. The [separate reconstruction](/home/user/data/research/llm-fundamentals/exp_00106/verify.log)
then matched the paid slots, votes, individual losses and decisions from
the raw forecasts using F105's alternative probability filter. A second run
[matched all 14 files](/home/user/data/research/llm-fundamentals/exp_00106/reproduction.log)
including the [viewer](../dev/earlier_page.py). The [table check](/home/user/data/research/llm-fundamentals/exp_00106/report-check.log)
verified the rounded values in all three score tables. [Offline browser checks](/home/user/data/research/llm-fundamentals/exp_00106/browser.log)
covered all 4,608 visit selections at desktop width and the first and last
passages at two narrower widths. The [CUDA suite](/home/user/data/research/llm-fundamentals/exp_00106/test-all.log)
passed on the RTX 3090. The closed exam stayed sealed.

From this directory use `make run verify page OUT=/tmp/f106-fresh` with a
new destination, Python 3.12.3 and NumPy 2.4.2. The replay runs on CPU.
Use `SOURCE` and `CONTROL` for copies of the F98 and F100 archives. The
first run used hash-checked local copies. The repeat used the original paths.

**Next proposal.** Hold each paid schedule fixed and allow a vote on every
paid block, including checks that start asleep. The fixed version already
exists as Clock. Compare Recent and Lag with and without this change, including
H stream loss. This can separate the cost of waiting for evidence from the
cost of choosing the wrong slots without adding a forecast.
