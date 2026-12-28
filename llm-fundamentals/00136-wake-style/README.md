# F00136 · Can an idle reader help when Shakespeare returns?

**Complete · 28 December 2026** · Source `exp/00136` (`18b7500e`) · [Plan](../tasks/00124-wake-style.md) · [Replay](../dev/wake_style.py) · [Reproduce](Makefile)

**The first 32 targets were enough to choose a reader on
average.** This saved 37.50% of forecasts with at most 0.01797
extra bits per character on either style. Waiting for the
continuation to agree cut the largest average penalty to
0.00204 and still saved about 30%. Both rules start both
readers on every passage.

[Switch between seeds and styles](/home/user/data/research/llm-fundamentals/exp_00136/001_wake/comparison.html) · [Scores](/home/user/data/research/llm-fundamentals/exp_00136/001_wake/summary.json) · [Decisions](/home/user/data/research/llm-fundamentals/exp_00136/001_wake/rows.npy)

## What inactivity concealed

After [F132](../00132-first-gradual/README.md)'s first gradual
encounter with Shakespeare, the second reader won only eight
and eleven of the final 4,124 story updates. It still made
predictions throughout those stories. Keeping it off at test
time improved story loss by about 0.010 in both seeds. It cost
**0.699 and 0.723** on Shakespeare. The second reader alone
would have beaten the first on 505 and 506 of the 506
Shakespeare suffixes.

At one Shakespeare passage per 32, the first mixing density
in F132, those large losses would raise the pooled average by
only **0.01175 and 0.01261**. A 0.03 tolerance on that average
would allow the learner to retire a valuable reader. This is
a reweighting of fixed probes. We did not simulate a new stream.

## Frozen comparison

Use only F132's final Twice target losses on 506 open
stories and 506 open Shakespeare passages per seed. Reset
every passage. Labels enter only the breakdown. Earlier
aggregate scores were known. Score the last 96 targets in
bits per character. Charge a forecast for each target per
active reader, including the full prefix. Reuse prefix state.

- **Always** runs both readers throughout. Start each suffix
  with equal shares and reweight by the probability of each
  observed character before predicting the next.
- **Prefix** keeps the better reader over the first 32 targets.
- **Agree** uses [F116](../00116-prefix-agreement/README.md).
  Mix until that prefix winner also leads by eight bits on
  the suffix. Both predict the crossing target. The winner
  takes the rest alone. No agreement means full mixing.
- **Clock** mixes for 22 suffix targets then keeps their
  winner. All ties favor the first reader.
- **Never** uses only the first reader, the one with more
  recent updates, even on the prefix.

Require at most +0.03 on each style and at least 15% fewer
forecasts across the equal-size probes in each seed. Changes
use unrounded scores. Forecasts cover 1,012 passages per row.

| Seed | Rule | Story | Change | Shakespeare | Change | Forecasts | Saved |
|---|---|---:|---:|---:|---:|---:|---:|
| 2702 | Always | 1.67409 | 0 | 2.53050 | 0 | 259,072 | 0% |
| 2702 | Prefix | 1.68605 | +0.01196 | 2.54087 | +0.01038 | 161,920 | 37.50% |
| 2702 | Agree | 1.67613 | +0.00204 | 2.53247 | +0.00198 | 180,749 | 30.23% |
| 2702 | Clock | 1.69399 | +0.01990 | 2.56081 | +0.03031 | 184,184 | 28.91% |
| 2702 | Never | 1.66367 | −0.01042 | 3.22949 | +0.69900 | 129,536 | 50.00% |
| 2703 | Always | 1.65184 | 0 | 2.50066 | 0 | 259,072 | 0% |
| 2703 | Prefix | 1.65845 | +0.00661 | 2.51863 | +0.01797 | 161,920 | 37.50% |
| 2703 | Agree | 1.65181 | −0.00003 | 2.50176 | +0.00111 | 181,499 | 29.94% |
| 2703 | Clock | 1.67275 | +0.02091 | 2.53469 | +0.03403 | 184,184 | 28.91% |
| 2703 | Never | 1.64154 | −0.01030 | 3.22369 | +0.72304 | 129,536 | 50.00% |

**Prefix and Agree both passed.** Clock missed on Shakespeare
in each seed despite using more forecasts than Agree.
We chose 22 from F116. The work differences of 3.39 and
2.65 shared targets exceeded the two-target matching limit.
Clock also chooses using different evidence. Its result
cannot isolate the value of varying the wait.

## Where agreement helped

Dual counts suffix targets predicted by both. First, second
and both count who finished under Agree. Lost counts early
decisions where the discarded reader would have won on the
remaining targets, checked afterwards. For Prefix the
remaining targets are the whole suffix.

| Seed | Style | Dual | First | Second | Both | Agree lost | Prefix lost |
|---|---|---:|---:|---:|---:|---:|---:|
| 2702 | Stories | 19.02 | 487 | 3 | 16 | 7 | 19 |
| 2702 | Shakespeare | 18.19 | 1 | 489 | 16 | 8 | 18 |
| 2703 | Stories | 20.07 | 487 | 1 | 18 | 2 | 17 |
| 2703 | Shakespeare | 18.62 | 1 | 487 | 18 | 5 | 19 |

On **67 of 68** cases where Agree kept both to the end,
Prefix chose the worse reader for the suffix. For example,
on Shakespeare passage 299, Prefix kept the first reader in
both seeds, costing 1.518 and 1.776 over Always. Agree kept both.
Agreement can still fail. In seed 2702 it chose the first
reader seven targets into Shakespeare passage 438 and lost
0.917 over Always on that passage. [Inspect these cases](/home/user/data/research/llm-fundamentals/exp_00136/decisions.log).

This tests release **after** trying the specialist. It saves
no stored weights. It establishes neither faster execution
nor an ability to start the second reader only when needed.
The seeds share texts and timing. The closed exam stayed
sealed. A next test would use only the first reader's prefix
loss to decide whether to call the second, charging its full
prefix catch-up and checking the rare style separately.

## Checks and reproduction

The [plan](../tasks/00124-wake-style.md) at `567dd2fd`
preceded the replay. We renamed the viewer files to avoid a
collision with F115, verified F115 stayed unchanged and
repeated both runs with identical outputs. The
[self-review](../dev/verify_wake_style.py) used a separate
target-by-target posterior calculation. It checked the two
pinned input files, F132 scores, all 10,120 decisions and
losses, forecast counts, thresholds and six offline tables.
The HTML check parsed selectors and cells. An additional [Chromium test](/home/user/data/research/llm-fundamentals/exp_00136/browser136.log) exercised all six panels offline at six widths.

Use one CPU with system Python and NumPy. Run
`make run page verify OUT=/tmp/wake-a`. Repeat with
`PRIOR` set to the reproduced F132 directory and
`OUT=/tmp/wake-b`. Run
`make compare OUT=/tmp/wake-a REPEAT=/tmp/wake-b`.
The archived replay and repeat agreed byte for byte on
scores, per-passage decisions and HTML. All 13 synthetic
tests passed before and after.

[Input hashes](/home/user/data/research/llm-fundamentals/exp_00136/inputs.sha256) · [Source hashes](/home/user/data/research/llm-fundamentals/exp_00136/source.sha256) · [Results](/home/user/data/research/llm-fundamentals/exp_00136/results.sha256) · [Verification](/home/user/data/research/llm-fundamentals/exp_00136/full.log) · [Repeat](/home/user/data/research/llm-fundamentals/exp_00136/compare.log) · [Tests](/home/user/data/research/llm-fundamentals/exp_00136/tests-after.log)
