# ts-00033 · Does the pair add anything beyond background activity?

**Complete · 2026-12-27** · Source `exp/ts-00033` · [Plan](../tasks/00007-discount-activity.md) · [CPU model](../dev/discount_activity.py) · [Reproduce](Makefile)

**The new check rejected all 64 false pairs that survived a shared rhythm and kept all 64
real pairs under the same rhythm.** When that rhythm ended, accuracy with hidden parents
rose from 62.70% to 75.27% and from 62.29% to 74.92%. The gain came entirely from falling
back to each receiver's constant guess. The other 256 decisions stayed unchanged, including
four false refusals and two false acceptances.

[Inspect the senders and guesses](/home/user/data/research/thalamus-sorter/exp_00033/001_discount_activity/comparison.html)
· [Counts and checks](/home/user/data/research/thalamus-sorter/exp_00033/001_discount_activity/summary.json)
· [All proposals and validation records](/home/user/data/research/thalamus-sorter/exp_00033/001_discount_activity/evidence.json)

## One receiver explains the change

In the shared rhythm case, switch to hidden parents, seed 31001, receiver 1. Senders 9 and 18
together predict 103 of 128 validation rows correctly. A constant predicts 76. This looks
like a useful connection. But counting how many of the **other 62 senders** are on predicts
112 correctly. The pair beats the constant by 27 wins and loses to the background by nine.

The receiver refuses the pair. On new independent, fair inputs the constant makes 761 correct
predictions out of 1,024. The pair would have made 632.

## Method

[ts-00032](../00032-refuse-links/README.md) selected two candidate senders for each of 32
receivers. It ranked all 64 senders by the correlation of change flags, tried the 28 pairs
among the top eight and fitted a four-entry majority table for each. It kept the best pair
only if that pair beat the receiver's majority bit by at least four net wins on 128 extra
training observations. Both predictors used 512 fitting observations.

Keep that requirement. Add **one more comparison** on the same 128 rows.

1. Count activity across the population on each row and subtract both proposed sender bits.
   At least 32 of the remaining 62 on means high activity. A tie means low.
2. Learn the majority receiver bit separately at low and high activity on the fitting rows.
   Ties and empty bins use the receiver's constant guess. Freeze both entries.
3. Require the pair to beat this background guess by at least four net wins too. A refusal
   still outputs the original constant. A refusal never triggers another search.

The learner gets no group, phase, rule, position or parent IDs. We checked all proposals and
training decisions against the saved ts-00032 training fields before testing. Both versions
were frozen on both seeds before drawing 1,024 new fair rows per seed. The two gates use
identical test rows here. They differ from the test draws used in ts-00032.

## Which decisions changed?

Entries give seed 31001 and then 31002. Kept counts receivers using the proposed pair out
of 32. With visible parents all 32 proposals were correct before filtering in every task.
With hidden parents every proposal is false. Overall test accuracy includes the constant
fallback, across 32,768 predictions per condition. A dash means no pair survived.

| Task | Parents | Kept before | Kept after | Before (%) | After (%) | Kept only after (%) |
|---|---|---:|---:|---:|---:|---:|
| Sparse AND | Visible | 32 / 28 | 32 / 28 | 100 / 96.91 | 100 / 96.91 | 100 / 100 |
| Sparse AND | Hidden | 0 / 0 | 0 / 0 | 75.27 / 74.92 | 75.27 / 74.92 | — / — |
| Changing XOR | Visible | 32 / 32 | 32 / 32 | 100 / 100 | 100 / 100 | 100 / 100 |
| Changing XOR | Hidden | 2 / 0 | 2 / 0 | 49.81 / 49.77 | 49.81 / 49.77 | 47.46 / — |
| Shared AND | Visible | 32 / 32 | 32 / 32 | 100 / 100 | 100 / 100 | 100 / 100 |
| Shared AND | Hidden | 32 / 32 | 0 / 0 | 62.70 / 62.29 | 75.27 / 74.92 | — / — |

In sparse AND each sender initially lights with probability 25%. In changing XOR, rates
alternate between 25% and 75%. In both tasks half the senders are slowed decoys. For both
tasks the activity table always predicted zero, exactly like the constant. The check could
therefore neither rescue the four genuine sparse AND pairs that lacked enough events nor
reject the two unrelated XOR pairs that won by chance.

In shared AND, all input rates change together every 16 observations between 1/8 and 7/8.
There are no slowed channels. True parents are either two observed senders or two senders
from an independent hidden ring under the same schedule. In both cases every receiver learned
to predict zero at low activity and one at high activity.

| Shared AND, both seeds | Pair minus constant | Pair minus background | Mean advantage over background |
|---|---:|---:|---:|
| Visible parents | +44 to +58 | +8 to +21 | +15.58 |
| Hidden parents | +14 to +37 | −16 to −2 | −9.61 |

Values are extra correct predictions out of 128. The gap has a simple explanation. A background
guess that tracks the phase perfectly predicts a hidden AND output with expected accuracy
of 87.5%. During sparse phases it is right 63/64 of the time. During dense phases it is right
49/64. An AND of two unrelated observed inputs gets about 80.52% because it often misses
a positive result in a dense phase. The expected difference is about nine losses per 128.
The true pair predicts every row correctly, about 16 wins above background.

**All [predeclared checks](../tasks/00007-discount-activity.md#predeclared-decision) passed
on both seeds.** For shared AND with hidden parents, the required improvement was at least
24 extra refusals and eight percentage points per seed. The check delivered 32 extra refusals
and 12.57 and 12.63 points. The weakest positive result remains sparse AND on seed 31002.
It retained the required 28 pairs and lost 3.09 points compared with forcing every pair.

## Costs and limits

Training needs one population count per row, two subtractions per receiver, two majority
entries and one more validation comparison. All 28 pair trials still occur. No count, extra
connection or learned background table is needed at deployment.

This check **assumes a shared population signal is available during learning**. The common
cause deliberately reaches every channel and has two well separated activity levels.
Two short synthetic recordings do not show that the rule works with localized causes,
weak synchrony or redundant senders. A useful pair that duplicates a good population guess
can also lose. A follow-up could decouple groups of senders and compare a global count with
a neighborhood estimated from training observations alone.

## Reproduction

Run in this directory with Python 3.10 or newer and the standard library.

```bash
make test
make verify
make run OUT=/tmp/ts33-copy
make verify OUT=/tmp/ts33-copy
```

The default verification regenerates JSON, the [offline comparison](../dev/discount_activity.html.in)
and checksums in memory, comparing every byte with
`~/data/research/thalamus-sorter/exp_00033/001_discount_activity/`.
An [independent audit](../dev/check_discount_activity.py) directly sums the 62 other bits,
checks 245,760 activity counts and fits 10,752 candidate tables. It recounts 49,152 validation
decisions and 393,216 test predictions per gate. The [tests](../dev/test_discount_activity.py)
include pair exclusion, tie handling, unchanged proposals and cutoff boundaries. Plain
`make run` creates a new numbered output directory.
