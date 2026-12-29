# F00142 · How much trust should a returning challenger get?

**Complete · 28 December 2026** · Source `exp/00142` (scorer `e63dc898`, lab `571a6c9a`) · [Plan](../tasks/00130-reentry.md) · [Policy](../dev/reentry.py) · [Makefile](Makefile)

**Giving the current winner 90% on reentry passed the replay
criteria on both seeds.** It helped 62 of 96 first returns
and left the other 34 unchanged within 1e-9 bits per character.
It made actual changes back to stories harder. It retained
92.44% of Error's advantage over Second in that direction.

Keep [Second](../00140-second-chance/README.md) as the reference.
It still had lower pooled first-return loss and used fewer
forecasts. Reentry warrants a fresh comparison with live timing.

[Explore individual returns](/home/user/data/research/llm-fundamentals/exp_00142/001_reentry/comparison.html) · [Summary](/home/user/data/research/llm-fundamentals/exp_00142/001_reentry/summary.json) · [Audit](/home/user/data/research/llm-fundamentals/exp_00142/first-audit.log) · [Repeat](/home/user/data/research/llm-fundamentals/exp_00142/compare.log)

## What changes

Use [F141](../00141-reopen/README.md)'s pre-update forecasts.
**Always** mixes two readers from the start of scoring.
**Second** checks for trouble at targets 32 and 64. **Error**
checks recent loss continuously when a solo reader is eligible.
After a release it waits 16 solo predictions before inviting a
challenger again. Each invitation begins at equal shares.

**Reentry** keeps the first invitation equal, even if it comes
late. On subsequent invitations it starts with 90% on the last
solo reader and 10% on the other. Each observed character
updates the shares by its likelihood under each reader. The
separate eight-bit release test still starts from zero. A
bad guess therefore costs more at a real change. The reader
can recover its share with new evidence.

All comparisons share the same twelve F135 Twice pairs, eight
draws each, and two training seeds. The two lanes of each
episode contain the same story stream with or without eight
Shakespeare passages. The first 64 passages calibrate the
alarms. The next 256 count, with targets 33–128 scored in
each. Both readers had scored all training examples before
the original winning updates. This replay changes no training,
activations, switches, releases or cached work.

## Did the setup allow a meaningful test?

The [input check](../dev/reader_preflight.py) authenticated 194
files per run against the F141 archive manifest. Each block of
32 had one return. On first returns the busy story reader
alone cost +0.71644 and +0.70152 against Always on the two
seeds. Second cost +0.00322 and +0.02237. On artificial joins,
the incoming reader alone beat the outgoing reader by 0.74054
toward Shakespeare and 0.48961 toward stories, on average.
Thus both a weak route and a working alternative were present.
These checks use known F141 results. They provide no new
out-of-sample confirmation.

## Natural passages

Lower bits per character are better. The limit was +0.03
against Always for the first four rows on each seed separately.
The pooled mixed stream had to stay within +0.003 of Error
and first returns had to beat Error. Each seed has 48 first
returns, 336 later, 11,904 ordinary stories in the mixed lane
and 12,288 passages per whole lane.

| Pooled | Always | Second | Error | Reentry | Reentry − Always, 2702 | 2703 |
|---|---:|---:|---:|---:|---:|---:|
| First | 2.52180 | 2.53459 | 2.54594 | 2.53737 | +0.00890 | +0.02224 |
| Later | 2.53058 | 2.53701 | 2.54597 | 2.53828 | +0.00659 | +0.00881 |
| Ordinary mixed stories | 1.69984 | 1.69382 | 1.69297 | 1.69288 | −0.00687 | −0.00705 |
| Plain | 1.70004 | 1.69400 | 1.69322 | 1.69313 | −0.00697 | −0.00686 |
| Mixed | 1.72576 | 1.72016 | 1.71963 | 1.71929 | −0.00644 | −0.00650 |

The improvement over Error averaged **0.00857** on first
returns and **0.00033** on the mixed stream. On seed 2703,
Error had missed the first-return limit at +0.03066. The 103
reopenings occurred on 62 first returns. Every one of these
passages improved, 32 on seed 2702 and 30 on 2703.

Charging the second reader through its last joint target,
Reentry saved 37.10% and 37.61% of Always's 256 forecasts on
the mixed stream, 37.83% and 38.47% on plain stories. Each
clears 35%. Pooled mixed savings were 37.35% against Second's
40.60%. First returns alone saved **14.23%** against Always.
Training cost was unchanged. Wall time for deployed predictions
was not measured.

## Changes inside a passage

Join the first 64 targets of a first-return passage to the
last 64 of its paired story or vice versa. Preserve state
across the join. Only the final 64 count. Each direction had
to beat Second on all 96 passages averaged together.

| Incoming reader | n | Always | Second | Error | Reentry |
|---|---:|---:|---:|---:|---:|
| Shakespeare | 96 | 2.87624 | 3.25550 | 2.79971 | 2.79988 |
| Stories | 96 | 2.19002 | 2.33919 | 2.05684 | 2.07818 |
| Shakespeare, eligible | 6 | 2.94092 | 3.41064 | 2.87861 | 2.90692 |
| Stories, eligible | 71 | 2.24786 | 2.41092 | 2.10410 | 2.12790 |
| Stories, actually rejoined | 48 | 2.30361 | 2.47427 | 2.01581 | 2.05101 |

Eligible means the outgoing reader was alone at target 64
after an earlier joint prediction. The incoming reader returned
on 6/6 and 48/71 such passages. These denominators matter.
Toward Shakespeare most passages did not require reentry.
On the 48 genuine returns to stories the penalty against
Error reached **0.03520**. Across all 96 it was **0.02134**.
The changed shares cannot fix the 23 missed invitations.
Synthetic joins may themselves provoke alarms.

## Checks and reproduction

From the repository root, with the LLM Python environment and
both archived F141 runs under `~/data/research/llm-fundamentals/exp_00141`,
choose a fresh destination. The original used local copies with
the same manifest. No GPU or model downloads are needed.

```sh
work=$(mktemp -d)
./lab run reentry --out "$work/exp_00142" --minutes 5
```

The [scorer](../dev/reader_trials.py) uses differences of
cumulative log evidence and checks the 50/50 control.
The [independent verifier](../dev/verify_reentry.py) reconstructs
all three control routes from previous losses, advances reader
probabilities one target at a time and accounts for catch-up.
Each run matched 4,718,592 natural and 18,432 joined losses
within 4.04 × 10⁻¹⁴ bits and all 49,152 passage charges exactly.
Both archives gave identical score arrays and summaries.
The independent repeats use the same draws. The closed exam
remained sealed.

Next, freeze the rule and test on new streams. Measure
actual elapsed time, count genuine reentries in both directions
and check the cost of protecting a wrong incumbent separately.
