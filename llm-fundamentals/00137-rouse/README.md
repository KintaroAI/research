# F00137 · Can a busy reader call its partner only when needed?

**Complete · 28 December 2026** · Source `exp/00137` (`1847b97d`) · [Plan](../tasks/00125-rouse.md) · [Scoring](../dev/rouse.py) · [Reproduce](Makefile)

**All 12 frozen pairs passed.** Reading one prefix first
saved **22.16% of target forecasts** across balanced probes.
The partner ran on 14.13% of stories and 97.23% of
Shakespeare passages. The worst Shakespeare penalty was
0.02337 bits per character against always running both,
inside the 0.03 limit. Calling at random at the same cost
lost another 0.28921 on Shakespeare on average.

[Inspect individual calls and missed passages](/home/user/data/research/llm-fundamentals/exp_00137/001_rouse/comparison.html) · [All scores](/home/user/data/research/llm-fundamentals/exp_00137/001_rouse/summary.json)

## Let the busy reader go first

[F134](../00134-partial-twice/README.md) saved storage but
kept forecasting with both paths. Here use the final **full**
Twice pairs from [F135](../00135-live-arrivals/README.md),
after Shakespeare arrived gradually and stories returned.
Keep every trial, including late alarms. Freeze both readers.

Call the reader that won more of the last 1,024 training
updates busy, first on ties. It won 1,019–1,024 times and
was the first reader in five trials. Use all 1,024 of its
pre-update losses on the first 32 targets of each passage.
Set a cutoff at their mean plus one sample standard deviation.

On each open passage, predict the first 32 targets with
the busy reader alone. **Rouse** calls the other reader if
and only if that prefix loss exceeds the cutoff. When called,
the partner also reads the prefix. Start the 96-target suffix
with equal shares and adjust the shares after each observed
character. Otherwise use the busy reader alone. The decision
sees no style, partner forecast, suffix or other test row.

## Was the prefix informative?

Blind gives the exact expected score of a uniformly random
subset with the same number of calls across both styles in
each trial. It uses the realized call count for evaluation
only. Never uses the busy reader alone. Each passage costs
128 targets with one reader or 256 with both. Losses below
are suffix bits per character, lower is better. Totals cover
12,144 evaluations.

| Policy | Stories | Shakespeare | Balanced | Target forecasts |
|---|---:|---:|---:|---:|
| Always | 1.66600 | 2.51157 | 2.08879 | 3,108,864 |
| Rouse | 1.65715 | 2.53080 | 2.09398 | 2,419,968 |
| Blind | 1.66144 | 2.82001 | 2.24072 | 2,419,968 |
| Never | 1.65571 | 3.20752 | 2.43161 | 1,554,432 |

Rouse beat Blind on both styles in every trial. Its advantage
on Shakespeare ranged from 0.27777 to 0.30181. Against Always,
the balanced loss rose only 0.00519, but the two styles moved
in opposite directions. The plan requires at most +0.03 on
**each** style and at least 15% fewer forecasts per trial.

Each call column counts passages out of 506. Gaps subtract
Always from Rouse. Even trials started from seed 2702, odd
trials from 2703.

| Trial | Busy reader | Cutoff | Story calls | Shakespeare calls | Story gap | Shakespeare gap | Saved |
|---|---:|---:|---:|---:|---:|---:|---:|
| 00 | 1 | 2.2224 | 73 | 494 | −0.00891 | +0.01738 | 21.99% |
| 01 | 2 | 2.2035 | 65 | 490 | −0.00901 | +0.01981 | 22.58% |
| 02 | 2 | 2.2089 | 73 | 491 | −0.00891 | +0.02182 | 22.13% |
| 03 | 2 | 2.2153 | 77 | 495 | −0.00868 | +0.01397 | 21.74% |
| 04 | 2 | 2.1789 | 81 | 496 | −0.00875 | +0.01456 | 21.49% |
| 05 | 1 | 2.2343 | 66 | 490 | −0.00906 | +0.02337 | 22.53% |
| 06 | 1 | 2.2071 | 72 | 490 | −0.00874 | +0.02164 | 22.23% |
| 07 | 2 | 2.2025 | 70 | 491 | −0.00894 | +0.02043 | 22.28% |
| 08 | 2 | 2.2291 | 72 | 489 | −0.00893 | +0.02275 | 22.28% |
| 09 | 1 | 2.2125 | 72 | 491 | −0.00884 | +0.01995 | 22.18% |
| 10 | 2 | 2.2177 | 67 | 496 | −0.00856 | +0.01437 | 22.18% |
| 11 | 1 | 2.1994 | 70 | 491 | −0.00892 | +0.02069 | 22.28% |

## The failures behind the averages

Skipping the partner helped on 5,203 of 5,214 skipped
stories. When the busy reader already predicts much better,
the equal mixture spends nearly one bit per suffix giving the
other reader a chance. On skipped stories the mean saving
was 0.01031 bits per character, close to 1/96.

Skipping hurt on **167 of 168 skipped Shakespeare passages**.
On those 168 decisions the mean penalty was 0.695 bits per
character and the worst was 1.974. The same three excerpts
slipped through in every trial. They accounted for 31.8% of
the net Shakespeare penalty. A passing style average can
still conceal large errors on individual passages.

Stories supplied 96.9% of the saved forecasts. Shakespeare
alone saved only 1.38%. These are offline counts from archived
predictions with both models kept available. Latency, cache
cost, training savings and the reverse direction after a long
run of Shakespeare remain untested. The two starts shared the
same open probes. F135 aggregate results were already known.
Test a change of the busy reader on new passages before using
this as a live policy.

## Verification

With F135 available run `make run verify OUT=/tmp/rouse-a`.
Repeat into a fresh directory with `PRIOR` pointing to the
F135 repeat, then run
`make compare OUT=/tmp/rouse-a REPEAT=/tmp/rouse-b`.

The F135 repeat changed only its audit and tests. After the
initial source check flagged that change, the [verifier](../dev/verify_rouse.py)
pinned both revisions and required identical raw input,
assignment, loss and score hashes. It reconstructed winners,
cutoffs and calls and scored the mixture one character at a
time. Both runs reproduced all calls, losses, costs, gates
and HTML exactly. Six CPU tests passed before and after.
Offline Chromium checked 24 views and 72 passage selections
at each of six widths. No training or closed exam access.

[Source hashes](/home/user/data/research/llm-fundamentals/exp_00137/source.sha256) · [Result hashes](/home/user/data/research/llm-fundamentals/exp_00137/results.sha256) · [Audit](/home/user/data/research/llm-fundamentals/exp_00137/full.log) · [Repeat](/home/user/data/research/llm-fundamentals/exp_00137/compare.log)
