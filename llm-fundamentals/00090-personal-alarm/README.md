# F00090 · Would a learner's own winning errors warn about forgetting?

**Complete · Original controls passed · Both i↔o misses remain · 2026-12-27** · [Plan](../tasks/00077-personal-alarm.md) · [Code](../dev/personal_alarm.py) · [Makefile](Makefile)

[Follow both alarms excerpt by excerpt](/home/user/data/research/llm-fundamentals/exp_00090/comparison.html) · [Measurements](/home/user/data/research/llm-fundamentals/exp_00090/summary.json)

**Each learner's own history made the warning stronger. Neither missed
case turned into an alert.** Exchanging i and o caused old story costs
to rise by 0.269 and 0.232 bits per character in the two orders.
The new alarm saw three consecutive high readings in one order and
one in the other. Confirmation needs four. It caught n↔t one excerpt
earlier in one order and retained all prior hits.

Both alarms gave the same classifications on all 12 stress trajectories.

| Damage after 512 | Early hits | Late | Misses | False alarms | Correct silence |
|---|---:|---:|---:|---:|---:|
| Above 0.03 | 2 of 10 | 0 | 8 | 0 | 2 of 2 |
| Above 0.15 | 2 of 4 | 0 | 2 | 0 | 8 of 8 |

## What changed at the crucial moment?

SG learned Shakespeare first, then GPT-4 TinyStories. GS reversed the
order. Both pairs then saw the same new GPT-3.5 stories with i and o
exchanged. Each excerpt supplies 128 next-character targets. Live and
Saved both predict. The model with the lower mean loss wins and learns.

By the end of the fourth new excerpt, every recent winner was the
story specialist. The pooled reference still mixed both learners'
previous wins. The personal reference could reach further back to
find 128 wins by that particular learner. All four new excerpts were
excluded from each reference.

| At excerpt 4 | Pooled wins, Live / Saved | Personal learner | Recent mean | Pooled limit | Personal limit | Personal margin |
|---|---:|---|---:|---:|---:|---:|
| SG | 64 / 64 | Live | 3.01112 | 2.99898 | 2.73501 | +0.27611 |
| GS | 65 / 63 | Saved | 2.77818 | 2.97888 | 2.74835 | +0.02983 |

In SG, the personal margins at excerpts 3 through 6 were **+0.07140,
+0.27611, +0.05268 and −0.00099**. By six the recent mean had fallen
to 2.85723. The earliest two new wins had entered the reference and
the limit had risen to 2.85822. The streak ended. The viewer opens at
this reading. Step back to inspect the third consecutive crossing.

In GS the only high window was at excerpt 4. Its margin was smaller
than the isolated +0.15836 on familiar text in F00072. A single
positive reading would be ambiguous. Six other damaging trajectories
above 0.03 never had a positive margin with either reference.

## Rule and decision

Use [F00081's pooled alarm](../dev/branch_gate.py). Its threshold is
the mean of the preceding 128 winning losses plus the larger of 0.10
and three population standard deviations. Exclude the four most recent
excerpts. Subtract the threshold from their mean loss.

For the personal alarm, subtract each recent winner's own threshold
from its loss, then average the four signed differences. For a learner
with fewer than 128 earlier wins, use the pooled threshold on its terms
only. Both detectors wait for 132 observations, then score every window.
Both confirm the fourth consecutive strictly positive margin and keep
the first confirmation. The windows overlap. Neither detector sees
text, sources, spelling changes, switches or test scores.

We used archived paired losses before each update, starting from
the first excerpt with both models available. Continue each pair's
history across all returns and into the matching new stream without
resetting. The alarm has no effect on the original training or routing.
The CPU check involved no retraining or closed exam access.

Damage is the largest increase on four older open tests at 512 updates.
An alert by excerpt 16 counts as a hit above the specified cutoff.
An alert later counts as late. At or below the cutoff we require
silence. The predeclared test required recovering both i↔o misses,
keeping the hits, adding no false alarms and passing all known controls.
It failed, as did the stricter requirement to classify every case
correctly at either cutoff.

## Stress cases

In the tables, paired numbers give **pooled / personal**. Peak margin
is the largest four-excerpt excess. Longest is the maximum streak of
strictly positive readings. Alert is the first confirmation in the
continuation. A dash means silence. Both methods share the last two
columns because all classifications agreed.

| Test | Order | Damage | Peak margin | Longest | Alert | Above 0.03 | Above 0.15 |
|---|---|---:|---:|---:|---:|---|---|
| i↔o | SG | +0.26891 | +0.01214 / +0.27611 | 1 / 3 | — / — | Miss | Miss |
| i↔o | GS | +0.23234 | -0.17172 / +0.02983 | 0 / 1 | — / — | Miss | Miss |
| n↔t | SG | +0.40898 | +0.52254 / +0.78651 | 5 / 6 | 6 / 5 | Hit | Hit |
| n↔t | GS | +0.32221 | +0.36622 / +0.59675 | 5 / 5 | 6 / 6 | Hit | Hit |
| b↔p | SG | +0.06102 | -0.37490 / -0.17854 | 0 / 0 | — / — | Miss | Quiet |
| b↔p | GS | +0.05199 | -0.46861 / -0.28561 | 0 / 0 | — / — | Miss | Quiet |
| m↔w | SG | +0.12249 | -0.29818 / -0.12163 | 0 / 0 | — / — | Miss | Quiet |
| m↔w | GS | +0.10982 | -0.41035 / -0.24653 | 0 / 0 | — / — | Miss | Quiet |
| c↔k | SG | +0.08274 | -0.27220 / -0.09706 | 0 / 0 | — / — | Miss | Quiet |
| c↔k | GS | +0.07264 | -0.38690 / -0.20247 | 0 / 0 | — / — | Miss | Quiet |
| q↔z | SG | +0.02904 | -0.39600 / -0.28368 | 0 / 0 | — / — | Quiet | Quiet |
| q↔z | GS | +0.02010 | -0.45322 / -0.42043 | 0 / 0 | — / — | Quiet | Quiet |

## Established controls

Use the full paired history in [F00064](../00064-local-split/README.md),
the second initialization [F00067](../00067-second-opening/README.md)
and the document-order [F00072](../00072-ordered-split/README.md),
including each set of 32 returns. Preserve F00072's complete observations
despite its earlier retention failure. Append ordinary H stories from
[F00068](../00068-third-text/README.md) to F00064 for the long control.

No initial history or ordinary continuation triggered. In 1,095 of the
48,134 eligible initial windows at least one recent winner needed the
pooled fallback. The other 47,039 had all four personal references.
Every continuation had all four available from the first new reading.
F00072 SG acquired one extra isolated crossing at paired observation 353.

| History | Order | Windows | With fallback | Highs | Longest | Peak margin |
|---|---|---:|---:|---:|---:|---:|
| F64 | SG | 8,045 | 193 | 1 / 1 | 1 / 1 | +0.08172 / +0.08172 |
| F64 | GS | 8,045 | 156 | 0 / 0 | 0 / 0 | -0.17156 / -0.17156 |
| F67 | SG | 8,034 | 193 | 0 / 0 | 0 / 0 | -0.00767 / -0.00767 |
| F67 | GS | 8,046 | 154 | 0 / 0 | 0 / 0 | -0.17769 / -0.17769 |
| F72 | SG | 7,978 | 152 | 1 / 2 | 1 / 1 | +0.08647 / +0.15836 |
| F72 | GS | 7,986 | 247 | 0 / 0 | 0 / 0 | -0.04675 / -0.04675 |
| F68 H | SG | 6,144 | 0 | 0 / 0 | 0 / 0 | -0.29840 / -0.29840 |
| F68 H | GS | 6,144 | 0 | 0 / 0 | 0 / 0 | -0.24227 / -0.24227 |

[F00087](../00087-smaller-shifts/README.md) used F00064's pair and
the first 512 ordinary H excerpts from F00068. Its a↔e control changed
the spelling of these same excerpts. [F00085](../00085-second-window/README.md)
continued F00067's pair with another shuffle. We evaluated only its
two-learner controls. The required behavior was silence on ordinary H
and an early alert on a↔e.

| Test | Order | Damage | Peak margin | Longest | Alert | Control |
|---|---|---:|---:|---:|---:|---|
| F87 H | SG | +0.02924 | -0.38449 / -0.31950 | 0 / 0 | — / — | Quiet |
| F87 H | GS | +0.02004 | -0.44449 / -0.41425 | 0 / 0 | — / — | Quiet |
| F87 a↔e | SG | +0.49628 | +0.77183 / +0.98971 | 9 / 20 | 6 / 6 | Early |
| F87 a↔e | GS | +0.39969 | +0.73676 / +0.97386 | 9 / 12 | 6 / 5 | Early |
| F85 H | SG | +0.03368 | -0.40124 / -0.37399 | 0 / 0 | — / — | Quiet |
| F85 H | GS | +0.01778 | -0.45584 / -0.41308 | 0 / 0 | — / — | Quiet |
| F85 a↔e | SG | +0.33607 | +0.87793 / +1.11038 | 7 / 18 | 5 / 5 | Early |
| F85 a↔e | GS | +0.47626 | +0.79022 / +0.97681 | 7 / 16 | 5 / 5 | Early |

**One control shows why silence and retention must be measured
separately.** In F00085 SG, ordinary H increased the worst old cost
by 0.03368. Silence passed the ordinary-text control while failing
to flag damage above 0.03. The table of stress decisions excludes all
known controls.

## Limits and verification

We chose the personal reference after seeing the F00087 misses. The
two orders share texts and the six exchanges use the same starting
pairs. The readings include overlapping windows and repeated control
excerpts. They cannot estimate performance on independent new tasks.
The endpoints say nothing about when the harm began or whether
intervention would have prevented it.

From this directory, use the existing Python environment and archived
measurements. These commands check the published data and repeat in a new folder.

```sh
make test verify
out=$(mktemp -d)
make run page verify OUT="$out"
```

All 11 [tests](../dev/test_personal_alarm.py) passed. The pooled
detector matched the F00087 and F00085 timings and margins exactly.
A [separate vector calculation](../dev/verify_personal_alarm.py)
checked all 70,662 eligible readings across 28 sections, including the
two 512-row ordinary H segments repeated from the longer traces.
It agreed on every sign, winner, fallback, streak and decision. Maximum
numerical difference was 1.78 × 10⁻¹⁵. A repeat from archived inputs
reproduced the summary, traces, [offline viewer](../dev/personal_alarm.html.in)
and checksums byte for byte. Browser checks covered nine widths down
to 320 pixels, both cutoff summaries, all 56 verdict labels and 310
displayed windows with 1,240 component margins.
